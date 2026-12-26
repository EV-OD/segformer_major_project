#!/usr/bin/env python3
"""Phase 5.1: SegFormer-B0 end to end in INT8, using only integer ops that the
accelerator has or will get (mm_ref.py: MATMUL, DWCONV; int_ops.py: LayerNorm,
softmax, table lookup, ADD, upsample, im2col). This is the golden model for the
phase 5 RTL and the place where the quantisation is designed.

    .venv/bin/python scripts/seg_int8.py              calibrate, run the variants, report
    .venv/bin/python scripts/seg_int8.py --quick      one variant, one test image

1. Float forward pass written out op by op (same math as transformers'
   SegformerForSemanticSegmentation), checked against the HF logits.
2. Decoder folded (model-aware): linear_proj[s] -> upsample -> concat ->
   linear_fuse -> BatchNorm is linear up to the ReLU, and upsampling commutes
   with a per-pixel linear map, so each stage gets one folded linear C_s -> 256
   at its own resolution, then upsample and sum. This removes the 1024 -> 256
   1 x 1 conv at 128 x 128 (4.3 GMAC, ~55 % of the model).
3. Calibration: per-tensor INT8 scales (max |x| or a percentile) from the float
   activations of calibration images; weights INT8 per output channel.
4. INT8 forward pass; per-tensor cosine vs float, class map vs the HF model.

Images: synthetic street-like scenes (export_layer.test_image); no Cityscapes
images are on this machine.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import int_ops as io  # noqa: E402
import mm_ref  # noqa: E402
from export_layer import MODEL, test_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
HEAD_DIM = 32
GELU_MIN = 0.17                  # |min GELU(x)| = 0.1700
SR = [8, 4, 2, 1]
CONF_MARGIN = 1.0                # "confident" pixel: float top-1 logit margin above this


def to2d(t):
    return t.detach().reshape(-1, t.shape[-1]).numpy()


def normalise(img):
    return (img / 255.0 - MEAN) / STD                                # [H, W, 3]


# ---------------------------------------------------------------- float model

def fold_decoder(m):
    """Folded decoder: per stage (W [256, C_s], b [256]) such that
    pre_relu = sum_s upsample(feat_s @ W_s.T + b_s)."""
    dh = m.decode_head
    wfu = dh.linear_fuse.weight.detach().double()[:, :, 0, 0]       # [256, 1024]
    bn = dh.batch_norm
    a = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
    c = bn.bias.double() - a * bn.running_mean.double()
    n = len(dh.linear_projections)
    out = []
    for s, lp in enumerate(dh.linear_projections):
        blk = wfu[:, (n - 1 - s) * 256:(n - s) * 256]               # concat order is reversed
        w = a[:, None] * (blk @ lp.proj.weight.double())
        b = a * (blk @ lp.proj.bias.double()) + (c if s == 0 else 0)
        out.append((w.detach(), b.detach()))
    return out


def ln_f(t, mod):
    return F.layer_norm(t, t.shape[-1:], mod.weight.double(), mod.bias.double(), mod.eps)


def lin_f(t, mod):
    return t @ mod.weight.double().T + mod.bias.double()


def fwd_float(m, img, rec, fold):
    """Float64 forward pass; rec(name, tensor) sees every quantisation point.
    Returns (HF-path logits [19, h, w], folded-path logits)."""
    x = torch.tensor(normalise(img).transpose(2, 0, 1)[None], dtype=torch.float64)
    rec("img", x[0].permute(1, 2, 0))
    feats = []
    for i, st in enumerate(m.segformer.stages):
        pe = st.patch_embeddings
        y = F.conv2d(x, pe.proj.weight.double(), pe.proj.bias.double(), pe.proj.stride, pe.proj.padding)
        H, W = y.shape[2:]
        t = y.flatten(2).transpose(1, 2)[0]
        rec(f"s{i}.pe", t)
        t = ln_f(t, pe.layer_norm)
        rec(f"s{i}.pe_ln", t)
        C = t.shape[1]
        for j, blk in enumerate(st.blocks):
            n = f"s{i}.b{j}"
            a = ln_f(t, blk.layernorm_before)
            rec(n + ".ln1", a)
            att = blk.attention
            q = lin_f(a, att.q_proj)
            rec(n + ".q", q)
            kv = a
            if SR[i] > 1:
                sr = att.sequence_reduction
                r = F.conv2d(a.T.reshape(1, C, H, W), sr.sequence_reduction.weight.double(),
                             sr.sequence_reduction.bias.double(), SR[i])
                r = r.flatten(2).transpose(1, 2)[0]
                rec(n + ".sr", r)
                kv = ln_f(r, sr.layer_norm)
                rec(n + ".sr_ln", kv)
            k = lin_f(kv, att.k_proj)
            v = lin_f(kv, att.v_proj)
            rec(n + ".k", k)
            rec(n + ".v", v)
            ctx = []
            for h in range(C // HEAD_DIM):
                hs = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
                sc = q[:, hs] @ k[:, hs].T * HEAD_DIM ** -0.5
                rec(n + f".h{h}.sc", sc)
                ctx.append(torch.softmax(sc, -1) @ v[:, hs])
            ctx = torch.cat(ctx, 1)
            rec(n + ".ctx", ctx)
            o = lin_f(ctx, att.o_proj)
            rec(n + ".o", o)
            t = t + o
            rec(n + ".res1", t)
            a2 = ln_f(t, blk.layernorm_after)
            rec(n + ".ln2", a2)
            mlp = blk.mlp
            h1 = lin_f(a2, mlp.fc1)
            rec(n + ".fc1", h1)
            C4 = h1.shape[1]
            dw = mlp.dwconv.dwconv
            h2 = F.conv2d(h1.T.reshape(1, C4, H, W), dw.weight.double(), dw.bias.double(), 1, 1, groups=C4)
            h2 = h2.flatten(2).transpose(1, 2)[0]
            rec(n + ".dw", h2)
            g = F.gelu(h2)
            rec(n + ".gelu", g)
            h3 = lin_f(g, mlp.fc2)
            rec(n + ".fc2", h3)
            t = t + h3
            rec(n + ".res2", t)
        t = ln_f(t, st.layer_norm)
        rec(f"s{i}.out", t)
        feats.append((t, H, W))
        x = t.T.reshape(1, C, H, W)

    # decoder as in transformers
    dh = m.decode_head
    H0, W0 = feats[0][1], feats[0][2]
    ups = []
    for (t, H, W), lp in zip(feats, dh.linear_projections):
        y = lin_f(t, lp.proj).T.reshape(1, -1, H, W)
        ups.append(F.interpolate(y, size=(H0, W0), mode="bilinear", align_corners=False))
    y = F.conv2d(torch.cat(ups[::-1], 1), dh.linear_fuse.weight.double())
    bn = dh.batch_norm
    y = F.batch_norm(y, bn.running_mean.double(), bn.running_var.double(), bn.weight.double(),
                     bn.bias.double(), False, 0.0, bn.eps)
    y = F.conv2d(F.relu(y), dh.classifier.weight.double(), dh.classifier.bias.double())
    logits_hf = y[0]

    # folded decoder, summed from the deepest stage up (the INT8 order)
    us = []
    for s, ((t, H, W), (wf, bf)) in enumerate(zip(feats, fold)):
        f = t @ wf.T + bf
        rec(f"dec.f{s}", f)
        us.append(F.interpolate(f.T.reshape(1, -1, H, W), size=(H0, W0), mode="bilinear",
                                align_corners=False)[0].permute(1, 2, 0))
    acc = us[3] + us[2]
    rec("dec.t32", acc)
    acc = acc + us[1]
    rec("dec.t321", acc)
    r = F.relu(acc + us[0])
    rec("dec.relu", r)
    lg = r @ dh.classifier.weight.double()[:, :, 0, 0].T + dh.classifier.bias.double()
    rec("dec.logits", lg)

    # phase 6.2: the sums as a pyramid, x 2 at a time (small intermediates; x 8 becomes three x 2)
    fs = [(t @ wf.T + bf).T.reshape(1, -1, H, W) for (t, H, W), (wf, bf) in zip(feats, fold)]
    p = fs[3]
    for s, n in ((2, "dec.p2"), (1, "dec.p1"), (0, "dec.p0")):
        p = F.interpolate(p, scale_factor=2, mode="bilinear", align_corners=False) + fs[s]
        if s == 0:
            p = F.relu(p)
        rec(n, p[0].permute(1, 2, 0))
    rec("dec.plogits", p[0].permute(1, 2, 0) @ dh.classifier.weight.double()[:, :, 0, 0].T + dh.classifier.bias.double())
    return logits_hf, lg.permute(2, 0, 1)


def is_pc_tensor(name):
    """LayerNorm outputs read only by matmuls: ln1 (q, SR conv / k, v), ln2 (fc1),
    sr_ln (k, v), stage outputs (next patch embedding, folded decoder)."""
    return name.endswith((".ln1", ".ln2", ".sr_ln")) or (name[0] == "s" and name.endswith(".out"))


class Calib:
    """Running max |x| (per tensor and per channel) and a high percentile of |x|."""

    def __init__(self, pct):
        self.pct, self.mx, self.pc, self.ch = pct, {}, {}, {}

    def __call__(self, name, t):
        a = np.abs(to2d(t))
        mx = float(a.max())
        pc = float(np.percentile(a, self.pct)) if a.size > 1000 else mx
        self.mx[name] = max(self.mx.get(name, 0.0), mx)
        self.pc[name] = max(self.pc.get(name, 0.0), pc)
        self.ch[name] = np.maximum(self.ch.get(name, 0.0), a.max(0))

    def scales(self, mode, per_channel=False):
        """Scale per tensor; with per_channel, a scale per channel for the LayerNorm
        outputs that feed only matmuls (folded into the matmul weights)."""
        src = self.mx if mode == "max" else self.pc
        sc = {k: max(v, 1e-8) / 127 for k, v in src.items()}
        if per_channel:
            for k in sc:
                if is_pc_tensor(k):
                    sc[k] = np.maximum(self.ch[k], 1e-3 * self.mx[k]) / 127
        return sc


class Keep:
    def __init__(self):
        self.t = {}

    def __call__(self, name, t):
        self.t[name] = to2d(t)


# ---------------------------------------------------------------- INT8 model

class Int8Model:
    """INT8 forward pass. var: softmax 'A' / 'B', add_bits 8 / 16."""

    def __init__(self, m, fold, S, var):
        self.m, self.fold, self.S, self.var = m, fold, S, var
        self.ops = []                    # (name, op, MACs) of the last run
        self.cos = {}
        self.trace = {}                  # name -> integer inputs / parameters, for names listed here
        self.ir = None                   # phase 5.5: a list -> one record per op (scripts/seg_program.py)

    def rec(self, **kw):
        """Layer IR record: name, op, src (input tensor names), hw (output grid), the integer
        parameters the op used and its output y."""
        if self.ir is not None:
            self.ir.append(kw)

    def q(self, name, x):
        return io.sat8(np.round(np.asarray(x) / self.S[name]))

    @staticmethod
    def _cos(a, b):
        a, b = a.reshape(-1), b.reshape(-1)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

    def check(self, name, xq, ref):
        if ref is not None and name in ref.t:
            self.cos[name] = self._cos(xq.astype(np.float64) * self.S[name], ref.t[name])

    def lin(self, name, xq, s_x, w, b, op="MATMUL", x_zp=0, src=None, hw=None, conv=None):
        """INT8 x [T, K] @ W[N, K].T + b at the scale of tensor `name`. An input
        zero point is folded into the bias: sum (x - zp) w = sum x w - zp sum w."""
        w = np.asarray(w, np.float64)
        b = np.zeros(w.shape[0]) if b is None else np.asarray(b, np.float64)
        if np.ndim(s_x):                       # per-channel input scales -> into the weights
            k, n = w.shape[1], len(s_x)
            sx = np.ones(k)
            sx[:k // n * n] = np.tile(s_x, k // n)     # im2col columns: (ky, kx, c), c fastest
            w, s_x = w * sx[None, :], 1.0
        s_w = np.maximum(np.abs(w).max(1), 1e-12) / 127
        wq = io.sat8(np.round(w / s_w[:, None]))
        bq = np.round(b / (s_x * s_w)).astype(np.int64) - x_zp * wq.astype(np.int64).sum(1)
        M, Sh = io.mult_shift(s_x * s_w / self.S[name])
        self.ops.append((name, op, xq.shape[0] * xq.shape[1] * w.shape[0]))
        y = mm_ref.matmul_ref(xq, wq, bq, M, Sh, 0)
        if name in self.trace:
            self.trace[name] = {"x": xq, "w": wq, "bias": bq, "M": M, "S": Sh, "y": y}
        self.rec(name=name, op="CONV" if conv else "MATMUL", src=[src], hw=hw, w=wq, bias=bq, M=M, S=Sh,
                 conv=conv, y=y)
        return y

    def ln(self, name, xq, s_x, mod, src=None, hw=None):
        g, b = mod.weight.detach().double().numpy(), mod.bias.detach().double().numpy()
        bias, M, Sh, eps_q = io.layernorm_params(g, b, self.S[name], mod.eps, s_x, xq.shape[1])
        self.ops.append((name, "LAYERNORM", 0))
        y = io.layernorm_ref(xq, bias, M, Sh, eps_q)
        if name in self.trace:
            self.trace[name] = {"x": xq, "bias": bias, "M": M, "S": Sh, "eps_q": eps_q, "y": y}
        self.rec(name=name, op="LN", src=[src], hw=hw, bias=bias, M=M, S=Sh, eps_q=eps_q, y=y)
        return y

    def add(self, name, aq, s_a, bq, s_b, src=(None, None), hw=None, out=None):
        ma, mb, sh = io.add_params(s_a, s_b, self.S[name], self.var["add_bits"])
        self.ops.append((name, "ADD", 0))
        y = io.add_ref(aq, bq, ma, mb, sh)
        self.rec(name=out or name, op="ADD", src=list(src), hw=hw, ma=ma, mb=mb, S=sh, y=y)
        return y

    def attention(self, n, q, kq, vq, H, W, names=(None, None, None)):
        S, ctx, heads = self.S, [], []
        s_q, s_k, s_v, s_c = S[n + ".q"], S[n + ".k"], S[n + ".v"], S[n + ".ctx"]
        for h in range(q.shape[1] // HEAD_DIM):
            hs = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
            s_sc = S[n + f".h{h}.sc"]
            nk = kq.shape[0]
            self.ops.append((n + f".h{h}.sc", "MATMUL_ACT", q.shape[0] * HEAD_DIM * nk))
            table = io.exp_table(s_sc)
            vh = vq[:, hs]
            if self.var["softmax"] == "B":           # the ATTN op of phase 5.3 (int_ops.attention_ref)
                prm = io.attn_params(s_q, s_k, s_v, s_sc, s_c, HEAD_DIM)
                c = io.attention_ref(q[:, hs], kq[:, hs], vh, prm[0], prm[1], table, prm[2], prm[3])
                heads.append((*prm, table))
                if n + ".attn" in self.trace:
                    self.trace[n + ".attn"] = self.trace.get(n + ".attn") or {"heads": []}
                    self.trace[n + ".attn"]["heads"].append({"params": prm, "table": table})
                self.ops.append((n + f".h{h}.softmax", "SOFTMAX", 0))
                self.ops.append((n + f".h{h}.av", "MATMUL_ACT", q.shape[0] * nk * HEAD_DIM))
                ctx.append(c)
                continue
            M, Sh = io.mult_shift(s_q * s_k * HEAD_DIM ** -0.5 / s_sc)
            sc = mm_ref.matmul_ref(q[:, hs], kq[:, hs], np.zeros(nk, np.int64), np.full(nk, M), Sh, 0)
            if self.var["softmax"] == "A":
                p = io.softmax_a(sc, table)
                M, Sh = io.mult_shift(np.full(HEAD_DIM, s_v / 127 / s_c))
                c = mm_ref.matmul_ref(p, vh.T, np.zeros(HEAD_DIM, np.int64), M, Sh, 0)
            else:
                e, sm = io.softmax_e(sc, table)
                k_const = s_v / s_c
                r_bits = int(np.floor(np.log2((1 << 23) * 127 / k_const)))
                r = io.recip_rows(sm, k_const, r_bits)
                c = io.sat8(io.shift_round((e @ vh.astype(np.int64)) * r[:, None], r_bits))
            self.ops.append((n + f".h{h}.softmax", "SOFTMAX", 0))
            self.ops.append((n + f".h{h}.av", "MATMUL_ACT", q.shape[0] * nk * HEAD_DIM))
            ctx.append(c)
        out = np.concatenate(ctx, 1)
        if n + ".attn" in self.trace:
            self.trace[n + ".attn"].update(q=q, k=kq, v=vq, ctx=out)
        self.rec(name=n + ".ctx", op="ATTN", src=list(names), hw=(H, W), heads=heads, keys=kq.shape[0], y=out)
        return out

    def run(self, img, ref=None):
        m, S, chk = self.m, self.S, self.check
        self.ops, self.cos = [], {}
        x = self.q("img", normalise(img))                             # [H, W, 3]
        s_x = S["img"]
        feats = []
        for i, st in enumerate(m.segformer.stages):
            pe = st.patch_embeddings
            k, stride = pe.proj.kernel_size[0], pe.proj.stride[0]
            cin = x.shape[2]
            kk = k * k * cin
            pad_c = (-kk) % 16
            cols, H, W = io.im2col(x, k, stride, k // 2, pad_c)
            w = pe.proj.weight.detach().double().numpy().transpose(0, 2, 3, 1).reshape(-1, kk)
            w = np.concatenate([w, np.zeros((w.shape[0], pad_c))], 1)
            if i == 0:                       # stage 1: the CPU writes the input im2col'd (5.4)
                self.rec(name="frame", op="INPUT", src=[], hw=(H, W), y=cols)
                conv = None
            else:
                conv = dict(k=k, s=stride, pad=k // 2, C=cin, Hin=x.shape[0], Win=x.shape[1])
            t = self.lin(f"s{i}.pe", cols, s_x, w, pe.proj.bias.detach().double().numpy(), "MATMUL (im2col)",
                         src="frame" if i == 0 else f"s{i - 1}.out", hw=(H, W), conv=conv)
            chk(f"s{i}.pe", t, ref)
            t = self.ln(f"s{i}.pe_ln", t, S[f"s{i}.pe"], pe.layer_norm, src=f"s{i}.pe", hw=(H, W))
            tn = f"s{i}.pe_ln"
            chk(f"s{i}.pe_ln", t, ref)
            s_t = S[f"s{i}.pe_ln"]
            C = t.shape[1]
            for j, blk in enumerate(st.blocks):
                n = f"s{i}.b{j}"
                att, mlp = blk.attention, blk.mlp
                a = self.ln(n + ".ln1", t, s_t, blk.layernorm_before, src=tn, hw=(H, W))
                chk(n + ".ln1", a, ref)
                s_a = S[n + ".ln1"]
                wb = lambda mod: (mod.weight.detach().double().numpy(), mod.bias.detach().double().numpy())  # noqa: E731
                q = self.lin(n + ".q", a, s_a, *wb(att.q_proj), src=n + ".ln1", hw=(H, W))
                kv, s_kv, kvn, kvhw = a, s_a, n + ".ln1", (H, W)
                if SR[i] > 1:
                    sr = att.sequence_reduction
                    cols, _, _ = io.im2col(a.reshape(H, W, C), SR[i], SR[i], 0)
                    w = sr.sequence_reduction.weight.detach().double().numpy().transpose(0, 2, 3, 1).reshape(C, -1)
                    kvhw = (H // SR[i], W // SR[i])
                    r = self.lin(n + ".sr", cols, s_a, w, sr.sequence_reduction.bias.detach().double().numpy(),
                                 "MATMUL (SR patches)", src=n + ".ln1", hw=kvhw,
                                 conv=dict(k=SR[i], s=SR[i], pad=0, C=C, Hin=H, Win=W))
                    chk(n + ".sr", r, ref)
                    kv = self.ln(n + ".sr_ln", r, S[n + ".sr"], sr.layer_norm, src=n + ".sr", hw=kvhw)
                    kvn = n + ".sr_ln"
                    chk(n + ".sr_ln", kv, ref)
                    s_kv = S[n + ".sr_ln"]
                kq = self.lin(n + ".k", kv, s_kv, *wb(att.k_proj), src=kvn, hw=kvhw)
                vq = self.lin(n + ".v", kv, s_kv, *wb(att.v_proj), src=kvn, hw=kvhw)
                for nm, tq in ((".q", q), (".k", kq), (".v", vq)):
                    chk(n + nm, tq, ref)
                ctx = self.attention(n, q, kq, vq, H, W, names=(n + ".q", n + ".k", n + ".v"))
                chk(n + ".ctx", ctx, ref)
                o = self.lin(n + ".o", ctx, S[n + ".ctx"], *wb(att.o_proj), src=n + ".ctx", hw=(H, W))
                chk(n + ".o", o, ref)
                t = self.add(n + ".res1", t, s_t, o, S[n + ".o"], src=(tn, n + ".o"), hw=(H, W))
                tn = n + ".res1"
                s_t = S[n + ".res1"]
                chk(n + ".res1", t, ref)
                a2 = self.ln(n + ".ln2", t, s_t, blk.layernorm_after, src=tn, hw=(H, W))
                chk(n + ".ln2", a2, ref)
                h1 = self.lin(n + ".fc1", a2, S[n + ".ln2"], *wb(mlp.fc1), src=n + ".ln2", hw=(H, W))
                chk(n + ".fc1", h1, ref)
                C4 = h1.shape[1]
                dw = mlp.dwconv.dwconv
                wd = dw.weight.detach().double().numpy()[:, 0]
                s_h1, s_dw = S[n + ".fc1"], S[n + ".dw"]
                s_d = np.maximum(np.abs(wd).reshape(C4, -1).max(1), 1e-12) / 127
                wdq = io.sat8(np.round(wd / s_d[:, None, None]))
                bdq = np.round(dw.bias.detach().double().numpy() / (s_h1 * s_d)).astype(np.int64)
                M, Sh = io.mult_shift(s_h1 * s_d / s_dw)
                h2 = mm_ref.dw_ref(h1.reshape(H, W, C4), wdq, bdq, M, Sh, 0).reshape(-1, C4)
                self.ops.append((n + ".dw", "DWCONV", H * W * C4 * 9))
                self.rec(name=n + ".dw", op="DW", src=[n + ".fc1"], hw=(H, W), w=wdq, bias=bdq, M=M, S=Sh, y=h2)
                chk(n + ".dw", h2, ref)
                gelu = lambda v: 0.5 * v * (1 + np.vectorize(math.erf)(v / math.sqrt(2)))  # noqa: E731
                s_g, zp_g = S[n + ".gelu"], 0
                if self.var.get("gelu_zp"):          # output range [-0.17, max]: all 256 codes
                    s_g = (S[n + ".gelu"] * 127 + GELU_MIN) / 255
                    zp_g = -128 + int(round(GELU_MIN / s_g))
                gl = io.sat8(io.make_lut(gelu, s_dw, s_g).astype(np.int64) + zp_g)
                g = io.lut_ref(h2, gl)
                if n + ".gelu" in self.trace:
                    self.trace[n + ".gelu"] = {"x": h2, "table": gl, "y": g}
                self.ops.append((n + ".gelu", "LUT (GELU)", 0))
                self.rec(name=n + ".gelu", op="LUT", src=[n + ".dw"], hw=(H, W), table=gl, y=g)
                if ref is not None:
                    self.cos[n + ".gelu"] = self._cos((g.astype(np.float64) - zp_g) * s_g, ref.t[n + ".gelu"])
                h3 = self.lin(n + ".fc2", g, s_g, *wb(mlp.fc2), x_zp=zp_g, src=n + ".gelu", hw=(H, W))
                chk(n + ".fc2", h3, ref)
                t = self.add(n + ".res2", t, s_t, h3, S[n + ".fc2"], src=(tn, n + ".fc2"), hw=(H, W))
                tn = n + ".res2"
                s_t = S[n + ".res2"]
                chk(n + ".res2", t, ref)
            t = self.ln(f"s{i}.out", t, s_t, st.layer_norm, src=tn, hw=(H, W))
            chk(f"s{i}.out", t, ref)
            feats.append((t, H, W))
            x, s_x = t.reshape(H, W, C), S[f"s{i}.out"]

        return self.decoder(feats, ref) if self.var.get("dec") == "sum" else self.decoder_pyr(feats, ref)

    def decoder_pyr(self, feats, ref=None):
        """Folded decoder as a pyramid (phase 6.2): p2 = up2(f3) + f2, p1 = up2(p2) + f1,
        p0 = relu(up2(p1) + f0), logits = classifier(p0); one UPADD op per level."""
        def folded(s):
            (t, H, W), (wf, bf) = feats[s], self.fold[s]
            f = self.lin(f"dec.f{s}", t, self.S[f"s{s}.out"], wf.numpy(), bf.numpy(), "MATMUL (folded decoder)",
                         src=f"s{s}.out", hw=(H, W))
            self.check(f"dec.f{s}", f, ref)
            return f.reshape(H, W, -1)
        p, pn = folded(3), "dec.f3"
        for s in (2, 1, 0):
            b = folded(s)                              # right before its UPADD: chained on chip
            n, (H, W) = f"dec.p{s}", b.shape[:2]
            ma, mb, sh = io.add_params(self.S[pn], self.S[f"dec.f{s}"], self.S[n], self.var["add_bits"])
            self.ops.append((n, "UPADD", 0))
            p = io.upadd_ref(p, b, ma, mb, sh, relu=s == 0)
            self.rec(name=n, op="UPADD", src=[pn, f"dec.f{s}"], hw=(H, W), f=2, ma=ma, mb=mb, S=sh, relu=s == 0,
                     y=p.reshape(-1, p.shape[2]))
            self.check(n, p, ref)
            pn = n
        return self.classify(p.reshape(H * W, -1), "dec.p0", "dec.plogits", H, W, ref)

    def classify(self, r, src, scale, H, W, ref):
        cl = self.m.decode_head.classifier
        S = self.S
        self.S = dict(S, **{"dec.logits": S[scale]})
        lg = self.lin("dec.logits", r, S[src], cl.weight.detach().double().numpy()[:, :, 0, 0],
                      cl.bias.detach().double().numpy(), src=src, hw=(H, W))
        self.check("dec.logits", lg, ref)
        self.S = S
        self.ops.append(("dec.argmax", "ARGMAX", 0))
        self.rec(name="dec.argmax", op="ARGMAX", src=["dec.logits"], hw=(H, W), y=lg.argmax(1).astype(np.uint8))
        return lg.reshape(H, W, -1)

    def decoder(self, feats, ref=None):
        """Folded decoder of phases 5.x: every stage upsampled to H/4, then three ADDs."""
        S, chk = self.S, self.check
        # folded decoder
        H0, W0 = feats[0][1], feats[0][2]
        us, uns = [], []
        for s, ((t, H, W), (wf, bf)) in enumerate(zip(feats, self.fold)):
            f = self.lin(f"dec.f{s}", t, S[f"s{s}.out"], wf.numpy(), bf.numpy(), "MATMUL (folded decoder)",
                         src=f"s{s}.out", hw=(H, W))
            un = f"dec.f{s}"
            chk(f"dec.f{s}", f, ref)
            f = f.reshape(H, W, -1)
            if H0 // H > 1:
                f = io.upsample_ref(f, H0 // H)
                self.ops.append((f"dec.u{s}", "UPSAMPLE", 0))
                self.rec(name=f"dec.u{s}", op="UP", src=[un], hw=(H0, W0), f=H0 // H, y=f.reshape(-1, f.shape[2]))
                un = f"dec.u{s}"
            us.append(f.reshape(-1, f.shape[2]))
            uns.append(un)
        acc = self.add("dec.t32", us[3], S["dec.f3"], us[2], S["dec.f2"], src=(uns[3], uns[2]), hw=(H0, W0))
        acc = self.add("dec.t321", acc, S["dec.t32"], us[1], S["dec.f1"], src=("dec.t32", uns[1]), hw=(H0, W0))
        pre = self.add("dec.relu", acc, S["dec.t321"], us[0], S["dec.f0"], src=("dec.t321", uns[0]), hw=(H0, W0),
                       out="dec.pre")                   # sum at the ReLU output's scale, then ReLU
        r = np.maximum(pre, 0).astype(np.int8)
        self.ops.append(("dec.relu", "RELU", 0))
        self.rec(name="dec.relu", op="RELU", src=["dec.pre"], hw=(H0, W0), y=r)
        chk("dec.relu", r, ref)
        return self.classify(r, "dec.relu", "dec.logits", H0, W0, ref)


# ---------------------------------------------------------------- evaluation

def miou(a, b, n=19):
    ious = []
    for c in range(n):
        u = np.sum((a == c) | (b == c))
        if u:
            ious.append(np.sum((a == c) & (b == c)) / u)
    return float(np.mean(ious))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--calib", type=int, default=4)
    ap.add_argument("--test", type=int, default=3)
    ap.add_argument("--pct", type=float, default=99.99)
    args = ap.parse_args()
    from transformers import SegformerForSemanticSegmentation
    m = SegformerForSemanticSegmentation.from_pretrained(MODEL).eval()
    fold = fold_decoder(m)
    out = ROOT / "data/seg_int8"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    cal = Calib(args.pct)
    with torch.no_grad():
        for seed in range(args.calib):
            img = test_image(seed=seed)
            lhf, lfold = fwd_float(m, img, cal, fold)
            if seed == 0:
                hf = m(pixel_values=torch.tensor(normalise(img).transpose(2, 0, 1)[None], dtype=torch.float32)).logits[0]
                d_hf = float((lhf - hf.double()).abs().max())
                d_fold = float((lhf - lfold).abs().max())
                print(f"float check: own forward vs HF logits max |d| {d_hf:.2e}, folded decoder vs HF path {d_fold:.2e}")
                assert d_hf < 1e-3 and d_fold < 1e-6
    print(f"calibrated on {args.calib} images, {len(cal.mx)} tensors ({time.time() - t0:.0f} s)")

    variants = [("max", "B", 8, True, False)] if args.quick else [
        ("max", "A", 8, False, False), ("max", "B", 8, False, False), ("max", "B", 16, False, False),
        ("max", "B", 8, True, False), ("pct", "B", 8, True, False), ("max", "B", 8, True, True),
        ("max", "A", 8, True, True)]
    tests = [100 + i for i in range(1 if args.quick else args.test)]
    refs = []
    with torch.no_grad():
        for seed in tests:
            img = test_image(seed=seed)
            keep = Keep()
            lhf, _ = fwd_float(m, img, keep, fold)
            srt = np.sort(lhf.numpy(), 0)
            refs.append((img, keep, lhf.argmax(0).numpy(), srt[-1] - srt[-2] > CONF_MARGIN))

    report = {"model": MODEL, "calib_images": args.calib, "test_images": tests, "variants": []}
    for calib, smx, bits, gzp, pc in variants:
        net = Int8Model(m, fold, cal.scales(calib, pc), {"softmax": smx, "add_bits": bits, "gelu_zp": gzp})
        agree, agree_c, ious, coss = [], [], [], []
        for img, keep, cls_f, conf in refs:
            t1 = time.time()
            lg = net.run(img, keep)
            cls_i = lg.argmax(2)
            agree.append(float(np.mean(cls_i == cls_f)))
            agree_c.append(float(np.mean((cls_i == cls_f)[conf])))
            ious.append(miou(cls_i, cls_f))
            coss.append(dict(net.cos))
        cos = {k: float(np.mean([c[k] for c in coss])) for k in coss[0]}
        name = f"scales {calib}, softmax {smx}, ADD {bits}-bit, GELU zp {'on' if gzp else 'off'}, LN out per channel {'on' if pc else 'off'}"
        worst = sorted(cos.items(), key=lambda kv: kv[1])[:5]
        print(f"{name}: class map agrees with float on {np.mean(agree) * 100:.2f} % of pixels "
              f"({np.mean(agree_c) * 100:.2f} % where float is confident), "
              f"mIoU vs float {np.mean(ious) * 100:.1f} %, logits cosine {cos['dec.logits']:.4f} "
              f"({time.time() - t1:.0f} s per image)")
        print("   lowest cosine: " + ", ".join(f"{k} {v:.4f}" for k, v in worst))
        report["variants"].append({"calib": calib, "softmax": smx, "add_bits": bits, "gelu_zp": gzp, "ln_per_channel": pc,
                                   "pixel_agreement": float(np.mean(agree)),
                                   "pixel_agreement_confident": float(np.mean(agree_c)), "miou_vs_float": float(np.mean(ious)),
                                   "cosine": cos})

    # layer list of the last run: op mix and MACs
    tot = {}
    for _, op, macs in net.ops:
        c = tot.setdefault(op, [0, 0])
        c[0] += 1
        c[1] += macs
    allm = sum(v[1] for v in tot.values())
    print(f"INT8 graph: {len(net.ops)} ops, {allm / 1e9:.3f} GMAC per 512 x 512 frame")
    for op, (cnt, macs) in sorted(tot.items(), key=lambda kv: -kv[1][1]):
        print(f"   {op:26s} {cnt:4d} ops  {macs / 1e9:6.3f} GMAC  {macs / max(allm, 1) * 100:5.1f} %")
    report["ops"] = [{"name": n, "op": o, "macs": mc} for n, o, mc in net.ops]
    report["op_summary"] = {op: {"count": c, "macs": mc} for op, (c, mc) in tot.items()}
    report["scales"] = cal.scales("max")
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"report -> {out / 'report.json'}")


if __name__ == "__main__":
    main()

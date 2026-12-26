#!/usr/bin/env python3
"""Integer reference models of the phase 5 ops (golden models for the RTL).

Every op takes and returns INT8 tensors, tokens x channels ([T, C], row-major
pixels, channels last) unless noted. The matmul and DWCONV models are in
mm_ref.py; this module adds:

  requant_ref    y = sat8(((x * M + round) >> S) + zp)          (REQUANT, op 0x12)
  add_ref        y = sat8(((a*Ma + b*Mb + round) >> S) + zp)    (ADD, op 0x13)
  lut_ref        y = table[x], a 256-entry table per layer      (GELU at any scale, exp)
  layernorm_ref  sum / sum of squares per token, rsqrt table, then the matmul
                 output stage ((acc + bias[c]) * M[c] >> S) with acc = x_hat in Q.F
  softmax_*      one score row per query: exp table on (max - score), row sum,
                 reciprocal; A = normalised P (INT8, scale 1/127), B = e kept,
                 1 / sum applied per row after P x V
  upsample_ref   bilinear, align_corners = False, integer factor f: exact, weights
                 are multiples of 1 / (2f) per axis
  im2col         patches for convolutions as matmul (patch embeddings, SR conv)

round = 1 << (S - 1) (0 if S = 0); >> is an arithmetic shift (floor).
"""
import numpy as np

RSQRT_BITS = 10          # rsqrt table index: m in [256, 1024)
RSQRT_Q = 19             # table value = round(2^19 / sqrt(m)), <= 32768
LN_F = 11                # x_hat in Q.11 (|x_hat| <= sqrt(C) <= 16)


def sat8(p):
    return np.clip(p, -128, 127).astype(np.int8)


def shift_round(p, s):
    p = np.asarray(p, np.int64)
    return (p + (1 << (s - 1))) >> s if s else p


def mult_shift(ratio, bits=16, smax=31):
    """Real multiplier(s) -> (M, S): M = round(ratio * 2^S), the largest S <= smax
    with |M| < 2^(bits-1). ratio scalar or per channel."""
    r = np.abs(np.asarray(ratio, np.float64)).max()
    lim = (1 << (bits - 1)) - 1
    s = smax if r == 0 else int(min(smax, np.floor(np.log2(lim / r))))
    m = np.round(np.asarray(ratio, np.float64) * 2.0 ** s)
    assert s >= 0 and np.abs(m).max() <= lim, (ratio, s)
    return m.astype(np.int64), s


def requant_ref(x, m, s, zp=0):
    return sat8(shift_round(np.asarray(x, np.int64) * m, s) + zp)


def add_ref(a, b, ma, mb, s, zp=0):
    return sat8(shift_round(a.astype(np.int64) * ma + b.astype(np.int64) * mb, s) + zp)


def add_params(s_a, s_b, s_y, bits=8):
    """Ma, Mb (signed bits-wide), S for y = a * s_a + b * s_b at scale s_y."""
    m, s = mult_shift(np.array([s_a / s_y, s_b / s_y]), bits)
    return int(m[0]), int(m[1]), s


def lut_ref(x, table):
    """table: 256 INT8 entries, index = x + 128."""
    return np.asarray(table, np.int8)[x.astype(np.int64) + 128]


def make_lut(fn, s_in, s_out):
    x = np.arange(-128, 128, dtype=np.float64) * s_in
    return sat8(np.round(fn(x) / s_out))


# ---------------- LayerNorm ----------------

def rsqrt_table():
    m = np.arange(1 << RSQRT_BITS, dtype=np.float64)
    t = np.zeros(1 << RSQRT_BITS, np.int64)
    t[1:] = np.round(2.0 ** RSQRT_Q / np.sqrt(m[1:]))
    return t


_RSQ = rsqrt_table()


def rsqrt_ref(v):
    """v > 0 (int64 array) -> (T, k) with 1 / sqrt(v) ~= T * 2^-(RSQRT_Q + k):
    m = v / 4^k in [256, 1024) (k may be negative), T = table[m]."""
    v = np.asarray(v, np.int64)
    L = np.zeros_like(v)
    nz = v > 0
    L[nz] = np.floor(np.log2(v[nz])).astype(np.int64) + 1          # bit length
    k = np.where(L > RSQRT_BITS, (L - RSQRT_BITS + 1) // 2, -((RSQRT_BITS - L) // 2))
    k = np.where(nz, k, 0)
    m = np.where(k >= 0, v >> (2 * np.maximum(k, 0)), v << (-2 * np.minimum(k, 0)))
    assert np.all((m[nz] >= 256) & (m[nz] < 1024))
    return _RSQ[np.where(nz, m, 0)], k


def layernorm_ref(x, bias, m, s, eps_q=0, zp=0):
    """x [T, C] int8. Per token: sum, sum of squares; d = C*x - sum = C (x - mean),
    v = C*sumsq - sum^2 + eps_q = C^2 (var + eps); x_hat = d / sqrt(v) in Q.LN_F:
        xh = (d * T + round) >> (RSQRT_Q + k - LN_F)
    then the matmul output stage: y = sat8(((xh + bias[c]) * M[c] + round) >> S)."""
    x = x.astype(np.int64)
    c = x.shape[1]
    sm = x.sum(1)
    sq = (x * x).sum(1)
    d = c * x - sm[:, None]
    v = c * sq - sm * sm + eps_q
    t, k = rsqrt_ref(v)
    sh = RSQRT_Q + k - LN_F
    assert sh.min() >= 1
    xh = (d * t[:, None] + (1 << (sh[:, None] - 1))) >> sh[:, None]
    return sat8(shift_round((xh + bias) * m, s) + zp)


def layernorm_params(gamma, beta, s_y, eps, s_x, c):
    """Real LayerNorm (gamma, beta, eps) on input scale s_x -> (bias, M, S, eps_q)
    for layernorm_ref with output scale s_y."""
    g = np.where(np.abs(gamma) < 1e-12, 1e-12, gamma)
    m, s = mult_shift(g / s_y * 2.0 ** -LN_F)
    bias = np.round(beta / g * 2.0 ** LN_F).astype(np.int64)
    eps_q = int(round(eps * c * c / s_x ** 2))
    assert np.abs(bias).max() < 1 << 24 and eps_q < 1 << 24   # widths of rtl/seg_accel_ln.v
    return bias, m, s, eps_q


def pack_ln_params(bias, m, eps_q):
    """LAYERNORM parameter block (rtl/seg_accel_ln.v): word 0 = eps_q, then per
    16-channel block 4 words bias[16] (INT32) and 2 words M[16] (INT16)."""
    c = len(bias)
    assert c % 16 == 0
    out = bytearray(int(eps_q).to_bytes(4, "little") + bytes(12))
    for c0 in range(0, c, 16):
        out += np.asarray(bias[c0:c0 + 16]).astype("<i4").tobytes()
        out += np.asarray(m[c0:c0 + 16]).astype("<i2").tobytes()
    assert len(out) == 16 + 6 * c
    return bytes(out)


def pack_lut(table):
    """LUT op table: 256 INT8, entry e = x + 128 at byte e (16 words)."""
    return np.asarray(table, np.int8).tobytes()


# ---------------- softmax / attention ----------------

def exp_table(s_sc, e_max=127):
    """e[i] = round(e_max * exp(-i * s_sc)), i = row max - score, 0..255."""
    return np.round(e_max * np.exp(-np.arange(256) * s_sc)).astype(np.int64)


def softmax_e(sc, table):
    """sc [T, M] int8 scores -> e [T, M] (0..127), row sums [T]."""
    sc = sc.astype(np.int64)
    e = table[sc.max(1, keepdims=True) - sc]
    return e, e.sum(1)


def softmax_a(sc, table, r_bits=16):
    """Scheme A: P = round(127 * e / sum) as INT8 (scale 1/127), via a per-row
    reciprocal r = round(127 * 2^r_bits / sum)."""
    e, sm = softmax_e(sc, table)
    r = (127 * (1 << r_bits) + sm // 2) // sm
    return sat8(shift_round(e * r[:, None], r_bits))


def recip_rows(sm, k_const, r_bits):
    """Scheme B row multiplier: round(k_const * 2^r_bits / sum) (one divide per row)."""
    return np.round(k_const * 2.0 ** r_bits / sm).astype(np.int64)


# ---------------- data layout ----------------

def upsample_acc(x, f):
    """The unrounded bilinear sum of upsample_ref, scale 1 / (4 f^2): (acc, log2(4 f^2))."""
    h, w, c = x.shape
    sh = int(np.log2(4 * f * f))
    assert 4 * f * f == 1 << sh

    def axis(n):
        o = np.arange(n * f)
        num = np.maximum(2 * o + 1 - f, 0)           # 2f * source coordinate
        i0 = num // (2 * f)
        fr = num - 2 * f * i0                        # weight of i1, units 1 / (2f)
        i1 = np.minimum(i0 + 1, n - 1)
        return i0, i1, 2 * f - fr, fr

    y0, y1, wy0, wy1 = axis(h)
    x0, x1, wx0, wx1 = axis(w)
    xi = x.astype(np.int64)
    rows = xi[y0] * wy0[:, None, None] + xi[y1] * wy1[:, None, None]
    acc = rows[:, x0] * wx0[None, :, None] + rows[:, x1] * wx1[None, :, None]
    return acc, sh


def upsample_ref(x, f):
    """x [H, W, C] int8 -> [f H, f W, C], bilinear, align_corners = False (PyTorch).
    Source coordinate (o + 0.5) / f - 0.5, clamped at 0; integer weights in
    units of 1 / (2f) per axis; y = (sum w_y w_x x + 2 f^2) >> log2(4 f^2)."""
    acc, sh = upsample_acc(x, f)
    return sat8((acc + (1 << (sh - 1))) >> sh)


def upadd_ref(a, b, ma, mb, s, relu=False):
    """UPADD (phase 6.2), x 2 only: y = sat8((U ma + 16 b mb + round) >> (s + 4)) with
    U = the unrounded x 2 upsample of a (scale 1 / 16), then ReLU. a [H, W, C], b [2H, 2W, C]."""
    acc, sh = upsample_acc(a, 2)
    y = sat8(shift_round(acc * ma + (b.astype(np.int64) << sh) * mb, s + sh))
    return np.maximum(y, 0).astype(np.int8) if relu else y


def im2col(x, k, stride, pad, c_pad=0):
    """x [H, W, C] int8 -> [Ho * Wo, k*k*C (+ c_pad zero columns)], order (ky, kx, c),
    zero padding."""
    h, w, c = x.shape
    xp = np.zeros((h + 2 * pad, w + 2 * pad, c), x.dtype)
    xp[pad:pad + h, pad:pad + w] = x
    ho, wo = (h + 2 * pad - k) // stride + 1, (w + 2 * pad - k) // stride + 1
    cols = [xp[ky:ky + stride * ho:stride, kx:kx + stride * wo:stride] for ky in range(k) for kx in range(k)]
    out = np.concatenate(cols, axis=2).reshape(ho * wo, k * k * c)
    if c_pad:
        out = np.concatenate([out, np.zeros((ho * wo, c_pad), x.dtype)], axis=1)
    return out, ho, wo


# ---------------- fused attention (phase 5.3, ATTN op 0x21) ----------------

RECIP_BITS = 10          # reciprocal table index: m in [512, 1024)
RECIP_Q = 24             # table value = round(2^24 / m), <= 32768


def recip_table():
    m = np.arange(1 << RECIP_BITS, dtype=np.float64)
    t = np.zeros(1 << RECIP_BITS, np.int64)
    t[512:] = np.round(2.0 ** RECIP_Q / m[512:])
    return t


_RCP = recip_table()


def attn_params(s_q, s_k, s_v, s_sc, s_ctx, d=32):
    """Scale chain of one attention layer -> (M_sc, S_sc, Kc, Rk):
    scores = sat8((q.k * M_sc + rnd) >> S_sc) at scale s_sc (M_sc unsigned 8 bit),
    ctx = sum e v / sum e at scale s_ctx, Kc = round(s_v / s_ctx * 2^Rk) < 2^15."""
    m, s = mult_shift(s_q * s_k / np.sqrt(d) / s_sc, bits=9)
    kr = s_v / s_ctx
    rk = int(np.floor(np.log2(32767 / kr)))
    kc = int(round(kr * 2.0 ** rk))
    assert 0 < m <= 255 and 0 < kc < 32768 and 0 <= rk < 32
    return int(m), s, kc, rk


def attention_ref(q, k, v, m_sc, s_sc, table, kc, rk):
    """One head, bit-exact with rtl/seg_accel_mm.v in ATTN mode.
    q [T, d], k [M, d], v [M, d] int8; table: exp table (exp_table), 256 entries 0..127.
      sc  = sat8((q k^T * M_sc + rnd) >> S_sc)              row max mx
      e   = table[mx - sc]                                  row sum sm (>= 127)
      sm  = m 2^x, m in [512, 1024)        r = min((Kc * RT[m] + 2^12) >> 13, 2^17 - 1)
      ctx = sat8((e v * r + rnd) >> (Rk + 11 + x))"""
    acc = q.astype(np.int64) @ k.astype(np.int64).T
    sc = sat8(shift_round(acc * m_sc, s_sc)).astype(np.int64)
    e = np.asarray(table, np.int64)[sc.max(1, keepdims=True) - sc]
    sm = e.sum(1)
    L = np.floor(np.log2(sm)).astype(np.int64) + 1
    x = L - RECIP_BITS
    mm = np.where(x >= 0, sm >> np.maximum(x, 0), sm << np.maximum(-x, 0))
    assert np.all((mm >= 512) & (mm < 1024))
    r = np.minimum((kc * _RCP[mm] + (1 << 12)) >> 13, (1 << 17) - 1)
    sh = rk + 11 + x
    p = (e @ v.astype(np.int64)) * r[:, None]
    return sat8((p + (1 << (sh[:, None] - 1))) >> sh[:, None])


def pack_attn_params(m_sc, s_sc, kc, rk, table):
    """ATTN parameter block (17 words): word 0 = M_sc [7:0], S_sc [15:8], Kc [31:16],
    Rk [39:32]; words 1-16 = exp table (byte i = table[i])."""
    w0 = m_sc | (s_sc << 8) | (kc << 16) | (rk << 32)
    return w0.to_bytes(16, "little") + np.asarray(table, np.int64).astype(np.uint8).tobytes()

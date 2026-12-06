#!/usr/bin/env python3
"""Phase 5.6: SegFormer-B0 on real Cityscapes images: float vs INT8 vs the board.

    .venv/bin/python scripts/eval_real.py --prepare     data/real/blob.bin + data/real/ref.npz
    (board: simple_test group 30 writes its class maps to RESULTS; scripts/read_results.tcl
     reads them back into data/real/board_cmaps.bin)
    .venv/bin/python scripts/eval_real.py --evaluate    mIoU table + data/real/vis/*.png

Images: Ultralytics cityscapes8 (8 Cityscapes images of Aachen, 2048 x 1024, with
labelId masks; Aachen is in the Cityscapes training split, so the model has seen
them and the absolute mIoU is optimistic; float vs INT8 vs board is the point).
Each image is resized to 1024 x 512 (the model's 512-1024 setting) and run as two
512 x 512 tiles (the hardware program is built for 512 x 512: at most 256 keys in
ATTN). Class maps (128 x 128 per tile, 1/4 resolution) are stitched to 128 x 256
and scaled to 2048 x 1024 (nearest) against the full-resolution labels.
INT8 scales are calibrated on the 4 'train' images' tiles.
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import int_ops as io  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/cityscapes8_dl/extracted/cityscapes8"
OUT = ROOT / "data/real"
MAGIC = 0x324C5246             # "FRL2"
TILE = 512
# Cityscapes labelId -> trainId (19 classes, 255 = ignore)
LABEL2TRAIN = {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11,
               25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18}
CLASSES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
           "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
           "motorcycle", "bicycle"]
PALETTE = np.array([[128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153],
                    [153, 153, 153], [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152],
                    [70, 130, 180], [220, 20, 60], [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100],
                    [0, 80, 100], [0, 0, 230], [119, 11, 32]], np.uint8)


def load():
    from PIL import Image
    items = []
    for split in ("train", "val"):
        for p in sorted((SRC / "images" / split).glob("*.png")):
            img = np.array(Image.open(p).convert("RGB"))
            small = np.array(Image.open(p).convert("RGB").resize((1024, 512), Image.BILINEAR))
            lab = np.array(Image.open(SRC / "masks" / split / p.name))
            gt = np.full(lab.shape, 255, np.uint8)
            for k, v in LABEL2TRAIN.items():
                gt[lab == k] = v
            items.append(dict(name=p.stem, split=split, img=img, small=small, gt=gt))
    return items


def tiles(small):
    return [np.ascontiguousarray(small[:, :TILE]), np.ascontiguousarray(small[:, TILE:])]


def prepare():
    import torch
    from transformers import SegformerForSemanticSegmentation
    import seg_int8 as si
    import seg_program as sp
    items = load()
    m = SegformerForSemanticSegmentation.from_pretrained(si.MODEL).eval()
    fold = si.fold_decoder(m)
    cal = si.Calib(99.99)
    with torch.no_grad():
        for it in items:
            if it["split"] == "train":
                for t in tiles(it["small"]):
                    si.fwd_float(m, t, cal, fold)
    S = cal.scales("max")
    net = si.Int8Model(m, fold, S, {"softmax": "B", "add_bits": 8, "gelu_zp": True})

    all_tiles, cm_int8, cm_float, cm_full = [], [], [], []
    for it in items:
        for t in tiles(it["small"]):
            all_tiles.append(t)
            lg = net.run(t)                                             # INT8 model
            cm_int8.append(lg.argmax(2).astype(np.uint8))
            with torch.no_grad():
                x = torch.tensor(si.normalise(t).transpose(2, 0, 1)[None], dtype=torch.float32)
                cm_float.append(m(pixel_values=x).logits[0].argmax(0).numpy().astype(np.uint8))
        with torch.no_grad():                                           # float, whole 512 x 1024 image
            x = torch.tensor(si.normalise(it["small"]).transpose(2, 0, 1)[None], dtype=torch.float32)
            cm_full.append(m(pixel_values=x).logits[0].argmax(0).numpy().astype(np.uint8))
        print(f"  {it['name']}: done")

    # the program: from tile 0's IR (parameters depend only on the scales, not on the image)
    net.ir = []
    net.run(all_tiles[0])
    prog = sp.Program(net.ir)
    qtab = np.stack([io.sat8(np.round(((np.arange(256) / 255.0 - si.MEAN[c]) / si.STD[c]) / S["img"]))
                     for c in range(3)])
    frame0 = sp.cpu_frame(all_tiles[0], qtab)
    assert np.array_equal(frame0, prog.t["frame"]["y"])
    assert np.array_equal(prog.t["dec.argmax"]["y"].reshape(128, 128), cm_int8[0])

    # blob: header, descriptors, weights, qtab, RGB tiles, expected INT8 class maps, tile 0's input
    secs, o = [], 4096
    def put(b):
        nonlocal o
        off = o
        secs.append((off, b))
        o = (off + len(b) + 4095) // 4096 * 4096
        return off
    desc = b"".join(d.to_bytes(32, "little") for _, d, _, _ in prog.layers)
    offs = [put(desc), put(bytes(prog.wblob)), put(qtab.astype(np.int8).tobytes()),
            put(b"".join(t.tobytes() for t in all_tiles)), put(b"".join(c.tobytes() for c in cm_int8)),
            put(frame0.tobytes())]
    hdr = struct.pack("<16I", MAGIC, 2, len(prog.layers), len(all_tiles), offs[0], offs[1], len(prog.wblob),
                      prog.arena, offs[2], offs[3], TILE, TILE, offs[4], offs[5], len(frame0.tobytes()),
                      prog.t["dec.argmax"]["off"])
    blob = bytearray(o)
    blob[:len(hdr)] = hdr
    for off, b in secs:
        blob[off:off + len(b)] = b
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "blob.bin").write_bytes(bytes(blob))
    np.savez_compressed(OUT / "ref.npz", cm_int8=np.array(cm_int8), cm_float=np.array(cm_float),
                        cm_full=np.array(cm_full), names=np.array([it["name"] for it in items]),
                        splits=np.array([it["split"] for it in items]))
    print(f"blob -> {OUT / 'blob.bin'}: {len(blob)} bytes, {len(prog.layers)} layers, {len(all_tiles)} tiles")


def miou(pred, gt, n=19):
    """Per-class IoU over all pixels of all images (Cityscapes style), ignoring 255."""
    v = gt != 255
    conf = np.bincount(gt[v].astype(np.int64) * n + pred[v], minlength=n * n).reshape(n, n)
    inter = np.diag(conf)
    union = conf.sum(0) + conf.sum(1) - inter
    present = conf.sum(1) > 0
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    return float(np.nanmean(iou[present])), iou, float(inter.sum() / max(conf.sum(), 1))


def stitch(maps):
    return np.concatenate([maps[0], maps[1]], axis=1)                    # 128 x 256


def full_res(cm):
    return np.repeat(np.repeat(cm, 8, 0), 8, 1)                          # -> 1024 x 2048


def colour(cm):
    c = PALETTE[np.minimum(cm, 18)]
    c[cm == 255] = 0
    return c


def evaluate():
    from PIL import Image, ImageDraw
    items = load()
    ref = np.load(OUT / "ref.npz")
    n = len(items)
    board = np.frombuffer((OUT / "board_cmaps.bin").read_bytes(), np.uint8)[:2 * n * 128 * 128].reshape(2 * n, 128, 128)
    rows = {"float, whole 512x1024 image": [], "float, two 512x512 tiles": [], "INT8 model (Python)": [],
            "board (KR260)": []}
    for i, it in enumerate(items):
        rows["float, whole 512x1024 image"].append(full_res(ref["cm_full"][i]))
        rows["float, two 512x512 tiles"].append(full_res(stitch(ref["cm_float"][2 * i:2 * i + 2])))
        rows["INT8 model (Python)"].append(full_res(stitch(ref["cm_int8"][2 * i:2 * i + 2])))
        rows["board (KR260)"].append(full_res(stitch(board[2 * i:2 * i + 2])))
    gt_all = np.stack([it["gt"] for it in items])
    print(f"board class maps = INT8 model: {np.mean(board == ref['cm_int8']) * 100:.3f} % of pixels "
          f"({int(np.sum(board != ref['cm_int8']))} differ)")
    print(f"{'':30s} {'mIoU all 8':>10s} {'pix acc':>8s} {'mIoU val 4':>10s}")
    res = {}
    val = np.array([it["split"] == "val" for it in items])
    for k, v in rows.items():
        p = np.stack(v)
        mi, iou, acc = miou(p, gt_all)
        mv, _, _ = miou(p[val], gt_all[val])
        res[k] = (mi, acc, mv, iou)
        print(f"{k:30s} {mi * 100:9.1f}% {acc * 100:7.1f}% {mv * 100:9.1f}%")
    fl = np.stack(rows["float, two 512x512 tiles"]); bd = np.stack(rows["board (KR260)"])
    print(f"board vs float (tiles): {np.mean(fl == bd) * 100:.2f} % of pixels agree")

    # pictures: per image: RGB | labels | float (tiles) | board, at 1024 x 512 each
    vis = OUT / "vis"
    vis.mkdir(exist_ok=True)
    panels = []
    for i, it in enumerate(items):
        def sm(a):
            return np.array(Image.fromarray(a).resize((1024, 512), Image.NEAREST))
        imgs = [it["small"], sm(colour(it["gt"])), sm(colour(rows["float, two 512x512 tiles"][i])),
                sm(colour(rows["board (KR260)"][i]))]
        titles = ["image", "label (Cityscapes)", "float model", "KR260 (INT8, this accelerator)"]
        W, H, pad = 1024, 512, 30
        canvas = Image.new("RGB", (2 * W + 10, 2 * (H + pad) + 10), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        for j, (a, t) in enumerate(zip(imgs, titles)):
            x, y = (j % 2) * (W + 10), (j // 2) * (H + pad + 10)
            d.text((x + 4, y + 6), t, fill=(0, 0, 0))
            canvas.paste(Image.fromarray(a), (x, y + pad))
        canvas.save(vis / f"{it['name']}.png")
        panels.append(canvas)
    # legend
    leg = Image.new("RGB", (19 * 110, 40), (255, 255, 255))
    d = ImageDraw.Draw(leg)
    for c in range(19):
        d.rectangle([c * 110 + 2, 8, c * 110 + 22, 28], fill=tuple(int(v) for v in PALETTE[c]))
        d.text((c * 110 + 26, 12), CLASSES[c], fill=(0, 0, 0))
    leg.save(vis / "legend.png")
    # overview: 8 rows of (image | label | float | board), headed columns, a caption per row, legend
    from PIL import ImageFont

    def font(name, size):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            return ImageFont.load_default()
    FT, FH, FS, FR, FL = (font("DejaVuSans-Bold.ttf", 40), font("DejaVuSans-Bold.ttf", 30), font("DejaVuSans.ttf", 23),
                          font("DejaVuSans.ttf", 24), font("DejaVuSans.ttf", 26))
    sw, sh, gx, mx = 640, 320, 20, 30
    width = 2 * mx + 4 * sw + 3 * gx
    top, cap, gap = 200, 40, 26
    leg_rows, leg_h = 2, 60
    height = top + n * (cap + sh + gap) + 40 + leg_rows * leg_h + 30
    ov = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(ov)
    d.text((mx, 28), "SegFormer-B0 on 8 real Cityscapes images: float model vs KR260 FPGA accelerator",
           fill=(17, 24, 39), font=FT)
    heads = [("Input image", "Cityscapes, Aachen (2048 × 1024)"),
             ("Ground-truth label", "Cityscapes annotation, black = not labelled"),
             ("Float model (PyTorch, fp32)", "two 512 × 512 halves"),
             ("KR260 FPGA accelerator (INT8)", "class map read back from the board")]
    for j, (h1, h2) in enumerate(heads):
        x = mx + j * (sw + gx)
        d.text((x, 110), h1, fill=(17, 24, 39), font=FH)
        d.text((x, 152), h2, fill=(90, 98, 110), font=FS)
    fl_all, bd_all = rows["float, two 512x512 tiles"], rows["board (KR260)"]
    for i, it in enumerate(items):
        y = top + i * (cap + sh + gap)
        mf = miou(fl_all[i][None], it["gt"][None])[0] * 100
        mb = miou(bd_all[i][None], it["gt"][None])[0] * 100
        d.text((mx, y + 6), f"Image {i + 1}: {it['name']}  ({it['split']})      mIoU on this image: "
               f"float {mf:.1f} %,  KR260 {mb:.1f} %", fill=(55, 65, 81), font=FR)
        a = [it["small"], colour(it["gt"]), colour(fl_all[i]), colour(bd_all[i])]
        for j, x in enumerate(a):
            ov.paste(Image.fromarray(x).resize((sw, sh), Image.NEAREST if j else Image.BILINEAR),
                     (mx + j * (sw + gx), y + cap))
    ly = top + n * (cap + sh + gap) + 20
    d.text((mx, ly), "Classes", fill=(17, 24, 39), font=FH)
    per = (19 + leg_rows - 1) // leg_rows
    cw = (width - 2 * mx - 160) // per
    for c in range(19):
        cx, cy = mx + 160 + (c % per) * cw, ly + (c // per) * leg_h
        d.rectangle([cx, cy + 4, cx + 34, cy + 34], fill=tuple(int(v) for v in PALETTE[c]), outline=(120, 120, 120))
        d.text((cx + 44, cy + 6), CLASSES[c], fill=(17, 24, 39), font=FL)
    ov.save(vis / "overview.png")
    lines = [f"| {k} | {v[0] * 100:.1f} % | {v[1] * 100:.1f} % | {v[2] * 100:.1f} % |" for k, v in res.items()]
    (OUT / "results.md").write_text("\n".join(lines) + "\n\nper-class IoU (board): " +
                                    ", ".join(f"{CLASSES[c]} {res['board (KR260)'][3][c] * 100:.0f}"
                                              for c in range(19) if not np.isnan(res['board (KR260)'][3][c])) + "\n")
    print(f"pictures -> {vis}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    a = ap.parse_args()
    if a.prepare:
        prepare()
    if a.evaluate:
        evaluate()


if __name__ == "__main__":
    main()

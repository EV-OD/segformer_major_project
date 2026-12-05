#!/usr/bin/env python3
"""Phase 5.7: one Cityscapes image on PyTorch CPU, PyTorch CUDA and the KR260 accelerator:
time per stage, power, and a collage.

    .venv/bin/python      scripts/compare_platforms.py --run cpu     -> data/compare/cpu.json
    .venv-cuda/bin/python scripts/compare_platforms.py --run cuda    -> data/compare/cuda.json
    .venv/bin/python      scripts/compare_platforms.py --collage     -> data/compare/collage.png

Same work on every platform: the 2048 x 1024 PNG is decoded and resized to
1024 x 512 (PC), then SegFormer-B0 runs on its two 512 x 512 halves (as on the
accelerator), then the 1/4-resolution class maps are argmax'd, stitched and
scaled to 2048 x 1024. PyTorch runs the float model (fp32); the accelerator runs
the INT8 model. Timings: median of N runs after warm-up. Power: CPU package from
Intel RAPL (needs a readable /sys/class/powercap/intel-rapl:0/energy_uj), GPU
from nvidia-smi power.draw (sampled every 50 ms); accelerator numbers come from
the board run (simple_test groups 29-31, INA260 on the K26 SOM's 5 V supply).
"""
import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/compare"
IMG = ROOT / "data/cityscapes8_dl/extracted/cityscapes8/images/val/aachen_000005_000019.png"
MASK = ROOT / "data/cityscapes8_dl/extracted/cityscapes8/masks/val/aachen_000005_000019.png"
MODEL = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
RAPL = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
N = 20

# measured on the board with checkpoint v0.16-phase5.7 (build/uart_57.log, build/uart_pw.log)
FPGA = {
    "cpu_input_ms_per_tile": 105.84,       # A53: quantise + im2col 7x7/4 (group 29 / 30)
    "accel_ms_per_tile": 155.81,            # accelerator, 141 layers (group 30 mean)
    "som_idle_w": 3.702, "som_cpu_w": 3.779, "som_run_w": 4.345,   # group 31, INA260 5 V SOM supply
}


def rapl_uj():
    try:
        return int(RAPL.read_text())
    except (PermissionError, FileNotFoundError, ValueError):
        return None


class GpuPower(threading.Thread):
    """nvidia-smi power.draw samples while running."""
    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self.stop = [], False

    def run(self):
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits",
                              "-lms", "50"], stdout=subprocess.PIPE, text=True)
        for line in p.stdout:
            if self.stop:
                break
            try:
                self.samples.append(float(line.strip()))
            except ValueError:
                pass
        p.terminate()


def run(dev):
    import torch
    from PIL import Image
    from transformers import SegformerForSemanticSegmentation
    torch.set_grad_enabled(False)
    device = torch.device(dev)
    m = SegformerForSemanticSegmentation.from_pretrained(MODEL).eval().to(device)
    mean = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    def once():
        t = {}
        t0 = time.perf_counter()
        img = Image.open(IMG).convert("RGB")
        t["decode"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        small = np.asarray(img.resize((1024, 512), Image.BILINEAR))
        t["resize"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        x = torch.from_numpy(small).permute(2, 0, 1)[None].float() / 255.0
        x = (x - mean) / std
        tiles = torch.cat([x[..., :512], x[..., 512:]], 0)       # two 512 x 512 halves
        t["normalise"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        tiles = tiles.to(device)
        sync()
        t["to_device"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        lg = m(pixel_values=tiles).logits
        sync()
        t["inference"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        cm = lg.argmax(1)
        sync()
        cm = cm.cpu().numpy().astype(np.uint8)
        t["argmax_to_host"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        full = np.repeat(np.repeat(np.concatenate([cm[0], cm[1]], 1), 8, 0), 8, 1)
        t["stitch_upscale"] = time.perf_counter() - t0
        return t, full

    for _ in range(3):
        once()
    runs, e0 = [], rapl_uj()
    gp = GpuPower() if dev == "cuda" else None
    if gp:
        gp.start()
        time.sleep(0.3)
    w0 = time.perf_counter()
    for _ in range(N):
        t, full = once()
        runs.append(t)
    wall = time.perf_counter() - w0
    e1 = rapl_uj()
    if gp:
        gp.stop = True
        time.sleep(0.2)
    # idle power for reference (2 s)
    i0, it0 = rapl_uj(), time.perf_counter()
    gidle = GpuPower() if dev == "cuda" else None
    if gidle:
        gidle.start()
    time.sleep(2.0)
    i1, it1 = rapl_uj(), time.perf_counter()
    if gidle:
        gidle.stop = True
    stages = {k: statistics.median(r[k] for r in runs) * 1000 for k in runs[0]}
    res = {
        "device": dev,
        "name": torch.cuda.get_device_name(0) if dev == "cuda" else
        subprocess.run(["sh", "-c", "lscpu | sed -n 's/Model name: *//p'"], capture_output=True, text=True).stdout.strip(),
        "torch": torch.__version__, "threads": torch.get_num_threads(),
        "stages_ms": stages, "total_ms": sum(stages.values()),
        "cpu_pkg_w": (e1 - e0) / 1e6 / wall if e0 is not None and e1 is not None and e1 > e0 else None,
        "cpu_pkg_idle_w": (i1 - i0) / 1e6 / (it1 - it0) if i0 is not None and i1 is not None and i1 > i0 else None,
        "gpu_w": statistics.mean(gp.samples) if gp and gp.samples else None,
        "gpu_idle_w": statistics.mean(gidle.samples) if gidle and gidle.samples else None,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{dev}.json").write_text(json.dumps(res, indent=1) + "\n")
    np.save(OUT / f"{dev}_cmap.npy", full)
    print(json.dumps(res, indent=1))


def collage():
    from PIL import Image, ImageDraw, ImageFont
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_real as er
    items = er.load()
    idx = [i for i, it in enumerate(items) if it["name"] == IMG.stem][0]
    it = items[idx]
    board = np.frombuffer((ROOT / "data/real/board_cmaps.bin").read_bytes(), np.uint8)[:2 * len(items) * 16384]
    board = board.reshape(-1, 128, 128)
    fpga = er.full_res(er.stitch(board[2 * idx:2 * idx + 2]))
    cpu = json.loads((OUT / "cpu.json").read_text())
    cuda = json.loads((OUT / "cuda.json").read_text()) if (OUT / "cuda.json").exists() else None
    maps = [("Cityscapes label", it["gt"]), ("PyTorch CUDA (fp32)", np.load(OUT / "cuda_cmap.npy") if cuda else None),
            ("PyTorch CPU (fp32)", np.load(OUT / "cpu_cmap.npy")), ("KR260 FPGA accelerator (INT8)", fpga)]

    def miou_of(p):
        return er.miou(p[None], it["gt"][None])[0] * 100

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
        bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
        small = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = bold = small = ImageFont.load_default()
    W, H, pad = 768, 384, 44
    cols = 3
    canvas = Image.new("RGB", (cols * W + (cols + 1) * 12, 2 * (H + pad) + 12 + 60), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    d.text((12, 12), f"SegFormer-B0 (Cityscapes) on one image: {IMG.stem}  (2048 x 1024, run as two 512 x 512 halves)",
           fill=(0, 0, 0), font=bold)
    panels = [("original image", it["img"])] + [(t, er.colour(m) if m is not None else None) for t, m in maps]
    for j, (title, a) in enumerate(panels):
        x, y = 12 + (j % cols) * (W + 12), 60 + (j // cols) * (H + pad + 6)
        if a is None:
            d.text((x + 4, y + 8), title + ": not run", fill=(160, 0, 0), font=font)
            continue
        extra = "" if j < 2 else f"   mIoU {miou_of(maps[j - 1][1]):.1f} %"
        d.text((x + 4, y + 8), title + extra, fill=(0, 0, 0), font=font)
        canvas.paste(Image.fromarray(a).resize((W, H), Image.BILINEAR if j == 0 else Image.NEAREST), (x, y + pad))
    # legend in the free cell
    x0, y0 = 12 + 2 * (W + 12), 60 + (H + pad + 6)
    d.text((x0 + 4, y0 + 8), "classes", fill=(0, 0, 0), font=font)
    for c in range(19):
        cx, cy = x0 + 10 + (c // 10) * 380, y0 + pad + 6 + (c % 10) * 34
        d.rectangle([cx, cy, cx + 26, cy + 24], fill=tuple(int(v) for v in er.PALETTE[c]))
        d.text((cx + 36, cy + 1), er.CLASSES[c], fill=(0, 0, 0), font=small)
    OUT.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT / "collage.png")
    agree = {k: float(np.mean(m == fpga)) for k, m in (("cpu", maps[2][1]), ("cuda", maps[1][1])) if m is not None}
    (OUT / "agreement.json").write_text(json.dumps({"fpga_vs": agree,
                                                     "miou": {t: miou_of(m) for t, m in maps[1:] if m is not None}}, indent=1))
    print(f"collage -> {OUT / 'collage.png'}; FPGA vs PyTorch pixel agreement {agree}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["cpu", "cuda"])
    ap.add_argument("--collage", action="store_true")
    a = ap.parse_args()
    if a.run:
        run(a.run)
    if a.collage:
        collage()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Selfie demo: one photo through SegFormer-B0 on PyTorch CPU, PyTorch CUDA and the KR260.

    HF_HOME=.venv/hf .venv-cuda/bin/python gui/selfie_app.py [--port 8765]
    then open http://localhost:8765 (camera access works on localhost)

Take a photo with the camera or upload one, then Apply: the photo is centre-cropped to
a square and resized to 512 x 512 (the tile the accelerator's program is built for),
then run on
  * PyTorch CPU (fp32), median of 5 runs, CPU package power from Intel RAPL
    (needs: sudo chmod o+r /sys/class/powercap/intel-rapl:0/energy_uj)
  * PyTorch CUDA (fp32), median of >= 10 runs, GPU power from nvidia-smi + CPU package
  * the KR260 accelerator (INT8): the board runs simple_test.elf in server mode
    (gui/board.py, "Boot board" in the page), SOM power from the INA260
and the page shows the class maps side by side with time, power and energy per
platform; "Download collage" saves the same as one PNG (also in data/demo/collages/).
The model is the Cityscapes one (street scenes, 19 classes): on a selfie expect
"person" plus building / vegetation / sky and so on around it.
"""
import argparse
import base64
import io
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".venv/hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path[:0] = [str(HERE), str(ROOT / "scripts")]
import board  # noqa: E402

MODEL = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
RAPL = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
CLASSES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
           "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
           "motorcycle", "bicycle"]
PALETTE = np.array([[128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153],
                    [153, 153, 153], [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152],
                    [70, 130, 180], [220, 20, 60], [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100],
                    [0, 80, 100], [0, 0, 230], [119, 11, 32]], np.uint8)
SIZE = 512
OUT = ROOT / "data/demo/collages"

S = {"models": "loading", "board": {"state_name": "unknown"}, "board_log": [], "booting": False,
     "cpu_name": "", "gpu_name": "", "idle": {}, "error": None}
JOBS = {}
RUN_LOCK = threading.Lock()
M = {}


def log_board(msg):
    S["board_log"].append(time.strftime("%H:%M:%S ") + msg)
    del S["board_log"][:-30]
    print("[board]", msg, flush=True)


def rapl_uj():
    try:
        return int(RAPL.read_text())
    except (PermissionError, FileNotFoundError, ValueError):
        return None


class GpuPower(threading.Thread):
    """nvidia-smi power.draw, sampled every 50 ms until stopped."""
    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self.stop, self.p = [], False, None

    def run(self):
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits",
                                   "-lms", "50"], stdout=subprocess.PIPE, text=True)
        for line in self.p.stdout:
            if self.stop:
                break
            try:
                self.samples.append(float(line.strip()))
            except ValueError:
                pass
        self.p.terminate()

    def finish(self):
        self.stop = True
        time.sleep(0.12)
        if self.p:
            self.p.terminate()
        return statistics.mean(self.samples) if self.samples else None


def load_models():
    try:
        import torch
        from transformers import SegformerForSemanticSegmentation
        torch.set_grad_enabled(False)
        M["torch"] = torch
        M["cpu"] = SegformerForSemanticSegmentation.from_pretrained(MODEL).eval()
        S["cpu_name"] = subprocess.run(["sh", "-c", "lscpu | sed -n 's/Model name: *//p'"],
                                       capture_output=True, text=True).stdout.strip()
        S["threads"] = torch.get_num_threads()
        S["torch"] = torch.__version__
        if torch.cuda.is_available():
            M["cuda"] = SegformerForSemanticSegmentation.from_pretrained(MODEL).eval().to("cuda")
            S["gpu_name"] = torch.cuda.get_device_name(0)
        x = torch.zeros(1, 3, SIZE, SIZE)
        for _ in range(2):
            M["cpu"](pixel_values=x)
            if "cuda" in M:
                M["cuda"](pixel_values=x.cuda())
                torch.cuda.synchronize()
        # idle power of the laptop, for reference
        e0, t0 = rapl_uj(), time.perf_counter()
        gp = GpuPower() if "cuda" in M else None
        if gp:
            gp.start()
        time.sleep(2.0)
        e1, t1 = rapl_uj(), time.perf_counter()
        S["idle"] = {"cpu_pkg_w": (e1 - e0) / 1e6 / (t1 - t0) if e0 is not None and e1 is not None and e1 > e0 else None,
                     "gpu_w": gp.finish() if gp else None}
        S["models"] = "ready"
    except Exception as e:                                              # noqa: BLE001
        S["models"] = "error"
        S["error"] = f"model load failed: {e}"
        traceback.print_exc()


def probe_board():
    s = board.status()
    S["board"] = s or {"state_name": "unreachable"}
    if s and s.get("magic_ok"):
        log_board(f"board server found: {s['state_name']}, {s['served']} images served so far")
    else:
        log_board("board server not running (Boot board loads it, ~40 s)" if s else "JTAG / board not reachable")


def boot_board():
    S["booting"] = True
    S["board"] = {"state_name": "booting"}
    try:
        S["board"] = board.boot(log_board)
    except Exception as e:                                              # noqa: BLE001
        log_board(f"boot failed: {e}")
        S["board"] = {"state_name": "error"}
    S["booting"] = False


# ------------------------------------------------------------------ inference
def preprocess(data_url):
    from PIL import Image, ImageOps
    t0 = time.perf_counter()
    raw = base64.b64decode(data_url.split(",", 1)[1])
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    t1 = time.perf_counter()
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((SIZE, SIZE), Image.LANCZOS)
    rgb = np.asarray(img, np.uint8).copy()
    t2 = time.perf_counter()
    return rgb, {"decode_ms": (t1 - t0) * 1000, "resize_ms": (t2 - t1) * 1000, "orig": [w, h]}


def torch_run(rgb, dev, min_runs, min_s):
    torch = M["torch"]
    m = M[dev]
    mean = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    def once():
        t = {}
        t0 = time.perf_counter()
        x = (torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0 - mean) / std
        t["normalise"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        x = x.to(dev)
        sync()
        t["to_device"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        lg = m(pixel_values=x).logits
        sync()
        t["inference"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        cm = lg.argmax(1)[0].to("cpu").numpy().astype(np.uint8)
        t["argmax"] = time.perf_counter() - t0
        return t, cm

    once()                                                              # warm (shapes may differ)
    gp = GpuPower() if dev == "cuda" else None
    if gp:
        gp.start()
        time.sleep(0.4)
    runs, e0, w0 = [], rapl_uj(), time.perf_counter()
    while len(runs) < min_runs or time.perf_counter() - w0 < min_s:
        t, cm = once()
        runs.append(t)
    wall = time.perf_counter() - w0
    e1 = rapl_uj()
    st = {k: statistics.median(r[k] for r in runs) * 1000 for k in runs[0]}
    return cm, {"stages": st, "runs": len(runs),
                "cpu_pkg_w": (e1 - e0) / 1e6 / wall if e0 is not None and e1 is not None and e1 > e0 else None,
                "gpu_w": gp.finish() if gp else None}


def colour(cm):
    return PALETTE[np.minimum(cm, 18)]


def up(cm):
    return np.repeat(np.repeat(cm, SIZE // cm.shape[0], 0), SIZE // cm.shape[1], 1)


def png(a):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def overlay(rgb, cm, alpha=0.55):
    return (rgb * (1 - alpha) + colour(up(cm)) * alpha).astype(np.uint8)


def class_shares(cm):
    h = np.bincount(cm.ravel(), minlength=19)[:19] / cm.size
    return [{"id": int(c), "name": CLASSES[c], "share": float(h[c])} for c in np.argsort(-h) if h[c] >= 0.005]


def fmt_w(v):
    return "n/a" if v is None else f"{v:.2f} W"


def summarise(pre, res):
    """Rows of (label, value, emphasis) per platform, plus headline numbers."""
    host = pre["decode_ms"] + pre["resize_ms"]
    out = {}
    idle = S["idle"]
    rapl_hint = "n/a (RAPL not readable)"
    if "cpu" in res:
        cm, r = res["cpu"]
        st = r["stages"]
        tot = host + st["normalise"] + st["to_device"] + st["inference"] + st["argmax"]
        pw = r["cpu_pkg_w"]
        out["cpu"] = {"title": "PyTorch CPU", "infer_ms": st["inference"], "total_ms": tot,
                      "power_w": pw, "energy_j": pw * st["inference"] / 1000 if pw else None,
                      "rows": [["Device", S["cpu_name"].replace("12th Gen Intel(R) Core(TM) ", "Intel "), 0],
                               ["Precision", f"fp32, {S.get('threads')} threads", 0],
                               ["Decode + crop/resize (PC)", f"{host:.1f} ms", 0],
                               ["Normalise", f"{st['normalise']:.1f} ms", 0],
                               ["Inference", f"{st['inference']:.1f} ms", 1],
                               ["Argmax + copy", f"{st['argmax']:.1f} ms", 0],
                               ["Image → class map", f"{tot:.0f} ms", 1],
                               ["Speed", f"{1000 / st['inference']:.1f} FPS", 0],
                               ["Power (running)", f"CPU package {fmt_w(pw)}" if pw else rapl_hint, 1],
                               ["Power (idle)", f"CPU package {fmt_w(idle.get('cpu_pkg_w'))}", 0],
                               ["Energy / inference", f"{pw * st['inference']:.0f} mJ" if pw else "n/a", 1],
                               ["Runs (median)", f"{r['runs']}", 0]]}
    if "cuda" in res:
        cm, r = res["cuda"]
        st = r["stages"]
        tot = host + st["normalise"] + st["to_device"] + st["inference"] + st["argmax"]
        g, c = r["gpu_w"], r["cpu_pkg_w"]
        pw = (g or 0) + (c or 0) if g else None
        out["cuda"] = {"title": "PyTorch CUDA", "infer_ms": st["inference"], "total_ms": tot,
                       "power_w": pw, "energy_j": pw * st["inference"] / 1000 if pw else None,
                       "rows": [["Device", S["gpu_name"].replace("NVIDIA GeForce ", "") + " (laptop)", 0],
                                ["Precision", f"fp32, PyTorch {S.get('torch', '').split('+')[0]}", 0],
                                ["Decode + crop/resize (PC)", f"{host:.1f} ms", 0],
                                ["Normalise + to GPU", f"{st['normalise'] + st['to_device']:.1f} ms", 0],
                                ["Inference", f"{st['inference']:.1f} ms", 1],
                                ["Argmax + to host", f"{st['argmax']:.1f} ms", 0],
                                ["Image → class map", f"{tot:.0f} ms", 1],
                                ["Speed", f"{1000 / st['inference']:.1f} FPS", 0],
                                ["Power (running)", f"GPU {fmt_w(g)} + CPU {fmt_w(c)}" if c else f"GPU {fmt_w(g)}, CPU {rapl_hint}", 1],
                                ["Power (idle)", f"GPU {fmt_w(idle.get('gpu_w'))}", 0],
                                ["Energy / inference", f"{pw * st['inference']:.0f} mJ" if pw and c else
                                 (f"{g * st['inference']:.0f} mJ (GPU only)" if g else "n/a"), 1],
                                ["Runs (median)", f"{r['runs']}", 0]]}
        if not c and g:
            out["cuda"]["power_w"], out["cuda"]["energy_j"] = g, g * st["inference"] / 1000
    if "fpga" in res:
        cm, r = res["fpga"]
        onboard = r["prep_ms"] + r["accel_ms"]
        link = r["xsdb_wall_ms"]
        pw, idlew, prepw = r["run_mw"] / 1000, r["idle_mw"] / 1000, r["prep_mw"] / 1000
        e_acc = pw * r["accel_ms"] / 1000
        out["fpga"] = {"title": "KR260 FPGA (ours)", "infer_ms": r["accel_ms"], "total_ms": host + onboard,
                       "power_w": pw, "energy_j": e_acc,
                       "rows": [["Device", f"KR260 (K26), PL {board.CLK_MHZ:.0f} MHz", 0],
                                ["Precision", "INT8, INT32 accumulate", 0],
                                ["Accelerator", f"{board.MACS} MACs, 2 DDR read ports", 0],
                                ["Decode + crop/resize (PC)", f"{host:.1f} ms", 0],
                                ["A53 input step", f"{r['prep_ms']:.1f} ms", 0],
                                [f"Inference ({r['layers']} layers)", f"{r['accel_ms']:.1f} ms", 1],
                                ["Argmax", "in the program", 0],
                                ["Image → class map", f"{host + onboard:.0f} ms", 1],
                                ["Speed", f"{1000 / r['accel_ms']:.1f} FPS", 1],
                                ["Video stream (board test)", f"{board.STREAM_FPS:.1f} FPS, input step in parallel", 0],
                                ["Power (running)", f"SOM {pw:.2f} W (input step {prepw:.2f} W)", 1],
                                ["Power (idle)", f"SOM {idlew:.2f} W", 0],
                                ["Energy / inference", f"{e_acc * 1000:.0f} mJ (+{prepw * r['prep_ms']:.0f} mJ input step)", 1],
                                ["JTAG link (not counted)", f"{link / 1000:.1f} s: upload {r['upload_ms']} ms, "
                                 f"readback {r['readback_ms']} ms, xsdb start", 0]]}
    return out


def collage(job, rgb, res, summ):
    """data/demo/collages/<time>.png: photo + one panel per platform, numbers under each."""
    from PIL import Image, ImageDraw, ImageFont

    def f(name, size):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            return ImageFont.load_default()
    T, H, R, B, Sm = (f("DejaVuSans-Bold.ttf", 30), f("DejaVuSans-Bold.ttf", 22), f("DejaVuSans.ttf", 16),
                      f("DejaVuSans-Bold.ttf", 16), f("DejaVuSans.ttf", 15))
    keys = [k for k in ("cpu", "cuda", "fpga") if k in res]
    cols = {"cpu": (75, 85, 99), "cuda": (37, 99, 235), "fpga": (234, 88, 12)}
    P, gap, mx, top = 480, 20, 28, 110
    n = 1 + len(keys)
    width = 2 * mx + n * P + (n - 1) * gap
    spec_y = top + 44 + P + 22
    height = spec_y + 17 * 27 + 90
    img = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((mx, 22), "SegFormer-B0 on your photo: PyTorch CPU vs PyTorch CUDA vs KR260 FPGA accelerator",
           fill=(17, 24, 39), font=T)
    d.text((mx, 66), "Centre-cropped and resized to 512 x 512 (one tile). Model: Cityscapes, 19 classes; "
           "class maps overlaid on the photo.", fill=(75, 85, 99), font=R)
    d.text((mx, top + 6), "Your photo (512 x 512)", fill=(17, 24, 39), font=H)
    img.paste(Image.fromarray(rgb).resize((P, P), Image.LANCZOS), (mx, top + 44))
    for j, k in enumerate(keys):
        x = mx + (j + 1) * (P + gap)
        d.rectangle([x - 6, top - 6, x + P + 6, height - 16], outline=cols[k], width=4)
        d.text((x, top + 6), summ[k]["title"], fill=cols[k], font=H)
        img.paste(Image.fromarray(overlay(rgb, res[k][0])).resize((P, P), Image.NEAREST), (x, top + 44))
        y = spec_y
        for label, value, em in summ[k]["rows"]:
            d.text((x + 4, y), label, fill=(75, 85, 99), font=Sm)
            vf = B if em else R
            lines, cur = [], ""
            for w in value.split(" "):                                  # wrap to the value column
                if cur and d.textlength(cur + " " + w, font=vf) > P - 222:
                    lines.append(cur)
                    cur = w
                else:
                    cur = (cur + " " + w).strip()
            for ln in lines + [cur]:
                d.text((x + 216, y), ln, fill=(17, 24, 39), font=vf)
                y += 24
            y += 3
        if k != "cpu" and "cpu" in res:
            d.text((x + 4, y + 6), f"Same pixels as PyTorch CPU: {np.mean(res[k][0] == res['cpu'][0]) * 100:.1f} %",
                   fill=(75, 85, 99), font=Sm)
    # classes present, under the photo
    present = sorted({c["id"] for k in keys for c in class_shares(res[k][0])})
    d.text((mx, spec_y), "Classes in the maps", fill=(17, 24, 39), font=H)
    for i, c in enumerate(present):
        cx, cy = mx + (i % 2) * (P // 2), spec_y + 40 + (i // 2) * 32
        d.rectangle([cx, cy, cx + 26, cy + 22], fill=tuple(int(v) for v in PALETTE[c]))
        d.text((cx + 34, cy + 2), CLASSES[c], fill=(17, 24, 39), font=R)
    ny = spec_y + 40 + ((len(present) + 1) // 2) * 32 + 16
    for line in ["Power: CPU = Intel RAPL package, GPU = nvidia-smi,", "FPGA = INA260 on the K26 SOM 5 V supply.",
                 "Energy / inference = running power x inference time.", "The FPGA's JTAG upload is a debug link,",
                 "not part of its time.", time.strftime("%Y-%m-%d %H:%M:%S")]:
        d.text((mx, ny), line, fill=(107, 114, 128), font=Sm)
        ny += 22
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"collage_{time.strftime('%Y%m%d_%H%M%S')}.png"
    img.save(p)
    return p


def run_job(jid, data_url):
    J = JOBS[jid]

    def step(name, state, note=""):
        J["steps"][name] = {"state": state, "note": note}

    try:
        with RUN_LOCK:
            if S["idle"].get("cpu_pkg_w") is None and rapl_uj() is not None:   # RAPL made readable later
                e0, t0 = rapl_uj(), time.perf_counter()
                time.sleep(1.0)
                S["idle"]["cpu_pkg_w"] = (rapl_uj() - e0) / 1e6 / (time.perf_counter() - t0)
            step("pre", "run")
            rgb, pre = preprocess(data_url)
            step("pre", "done", f"{pre['orig'][0]} x {pre['orig'][1]} → 512 x 512")
            J["input"] = png(rgb)
            res = {}
            step("cpu", "run")
            res["cpu"] = torch_run(rgb, "cpu", 5, 0.0)
            step("cpu", "done", f"{res['cpu'][1]['stages']['inference']:.0f} ms")
            if "cuda" in M:
                step("cuda", "run")
                res["cuda"] = torch_run(rgb, "cuda", 10, 1.5)
                step("cuda", "done", f"{res['cuda'][1]['stages']['inference']:.1f} ms")
            else:
                step("cuda", "skip", "no CUDA GPU")
            b = S["board"]
            if b.get("magic_ok") and b.get("state") in (1, 2):
                step("fpga", "run")
                cm, r = board.run(rgb, int(time.time() * 10) & 0x7FFFFFFF)
                if not r["ok"]:
                    raise RuntimeError(f"accelerator STATUS 0x{r['status']:x}")
                res["fpga"] = (cm, r)
                S["board"].update({k: r[k] for k in ("idle_mw", "served", "state", "state_name")})
                step("fpga", "done", f"{r['accel_ms']:.1f} ms")
            else:
                step("fpga", "skip", "board not running: Boot board first")
            step("collage", "run")
            summ = summarise(pre, res)
            path = collage(jid, rgb, res, summ)
            J["collage"] = str(path)
            out = {}
            for k, (cm, _) in res.items():
                out[k] = dict(summ[k], mask=png(colour(up(cm))), overlay=png(overlay(rgb, cm)),
                              classes=class_shares(cm),
                              agree_cpu=float(np.mean(cm == res["cpu"][0])) * 100 if k != "cpu" else None)
            J["result"] = {"pre": pre, "platforms": out, "collage_name": path.name}
            step("collage", "done", path.name)
            J["state"] = "done"
    except Exception as e:                                              # noqa: BLE001
        traceback.print_exc()
        J["state"] = "error"
        J["error"] = str(e)
        for v in J["steps"].values():
            if v["state"] == "run":
                v["state"] = "error"


# ------------------------------------------------------------------ HTTP
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/state":
            return self.send(200, {"models": S["models"], "error": S["error"], "board": S["board"],
                                   "booting": S["booting"], "board_log": S["board_log"][-8:],
                                   "cpu_name": S["cpu_name"], "gpu_name": S["gpu_name"],
                                   "rapl": rapl_uj() is not None, "busy": RUN_LOCK.locked()})
        if u.path == "/api/job":
            J = JOBS.get(q.get("id", [""])[0])
            if not J:
                return self.send(404, {"error": "no such job"})
            return self.send(200, {k: v for k, v in J.items() if k != "collage"})
        if u.path == "/api/collage":
            J = JOBS.get(q.get("id", [""])[0])
            if not J or "collage" not in J:
                return self.send(404, {"error": "no collage"})
            p = Path(J["collage"])
            self.send_response(200)
            data = p.read_bytes()
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Disposition", f'attachment; filename="{p.name}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n) if n else b"{}"
        if u.path == "/api/board/boot":
            if not S["booting"]:
                threading.Thread(target=boot_board, daemon=True).start()
            return self.send(200, {"ok": True})
        if u.path == "/api/board/refresh":
            threading.Thread(target=probe_board, daemon=True).start()
            return self.send(200, {"ok": True})
        if u.path == "/api/run":
            if S["models"] != "ready":
                return self.send(409, {"error": "models are still loading"})
            if RUN_LOCK.locked():
                return self.send(409, {"error": "a run is already in progress"})
            img = json.loads(body).get("image", "")
            if not img.startswith("data:image"):
                return self.send(400, {"error": "expected an image data URL"})
            jid = f"{int(time.time() * 1000):x}"
            JOBS[jid] = {"id": jid, "state": "run", "steps": {k: {"state": "wait", "note": ""} for k in
                                                              ("pre", "cpu", "cuda", "fpga", "collage")}}
            for old in list(JOBS)[:-5]:
                JOBS.pop(old, None)
            threading.Thread(target=run_job, args=(jid, img), daemon=True).start()
            return self.send(200, {"id": jid})
        self.send(404, {"error": "not found"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    threading.Thread(target=load_models, daemon=True).start()
    threading.Thread(target=probe_board, daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), H)
    print(f"selfie demo: http://localhost:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

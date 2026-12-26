"""KR260 access for the selfie demo: boot the board as a demo server, run one 512 x 512 image.

The board runs simple_test.elf in server mode (simple_test/src/demo_server.inc); the PC
talks to it over JTAG with xsdb (scripts/run_board.tcl to boot, scripts/demo_board.tcl
per image). JTAG is a debug link (~0.2 MB/s): its time is reported apart from the
board's own time.

    python3 gui/board.py boot | status | run <image>
"""
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
XSDB = "/tools/Xilinx/2025.2/Vitis/bin/xsdb"
CKPT = ROOT / "checkpoints/v0.19-phase8"
BIT, FSBL = CKPT / "design_1_wrapper.bit", CKPT / "fsbl.elf"
ELF = CKPT / "simple_test.elf"                                # has the server mode (demo_server.inc)
REAL_BLOB = ROOT / "data/real/blob.bin"                  # scripts/eval_real.py --prepare
DEMO = ROOT / "data/demo"
CLK_MHZ = 166.665
MACS = 1024                                              # matmul array of the checkpoint
STREAM_FPS = 31.0                                        # simple_test, 32 frames end to end (uart_8.log)
SV_MAGIC = 0x52565253
# mailbox words written by the board (demo_server.inc)
WORDS = ["state", "done", "prep_us", "cycles", "status", "idle_mw", "prep_mw", "run_mw",
         "samples", "ina", "served", "layers"]
STATES = {0: "starting", 1: "ready", 2: "busy", 3: "no program"}


def _xsdb(args, timeout):
    p = subprocess.run([XSDB, *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def _parse(mbox):
    w = struct.unpack("<32I", mbox)
    d = dict(zip(WORDS, w[16:16 + len(WORDS)]))
    d["magic_ok"] = w[0] == SV_MAGIC
    d["state_name"] = STATES.get(d["state"], "?") if d["magic_ok"] else "not running"
    return d


def status():
    """The server's mailbox, or None if the board / JTAG cannot be reached."""
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "mbox.bin"
        try:
            rc, out = _xsdb(["scripts/demo_board.tcl", "status", f], 30)
        except subprocess.TimeoutExpired:
            return None
        if rc or not f.exists():
            return None
        return _parse(f.read_bytes())


def make_blobs():
    """data/demo/blob.bin: data/real/blob.bin without its tiles; data/demo/mailbox.bin: the magic."""
    b = bytearray(REAL_BLOB.read_bytes())
    h = list(struct.unpack_from("<16I", b))
    h[3] = 0                                          # no tiles
    slim = b[:h[9]]
    struct.pack_into("<16I", slim, 0, *h)
    DEMO.mkdir(parents=True, exist_ok=True)
    (DEMO / "blob.bin").write_bytes(bytes(slim))
    (DEMO / "mailbox.bin").write_bytes(struct.pack("<32I", SV_MAGIC, *([0] * 31)))


def boot(log=print):
    """Program the PL, FSBL, app, program blob and mailbox; wait until the server is ready."""
    make_blobs()
    log(f"booting the KR260: bitstream, FSBL, app, {(DEMO / 'blob.bin').stat().st_size / 1e6:.1f} MB program over JTAG")
    t0 = time.time()
    rc, out = _xsdb(["scripts/run_board.tcl", BIT, FSBL, ELF, DEMO / "blob.bin", "0x60000000",
                     DEMO / "mailbox.bin", "0x64000000"], 600)
    if rc:
        raise RuntimeError("run_board.tcl failed:\n" + out[-2000:])
    log(f"loaded in {time.time() - t0:.0f} s; waiting for the server (idle power measurement)")
    for _ in range(30):
        s = status()
        if s and s["magic_ok"] and s["state"] == 1:
            log(f"board ready: {s['layers']} layers, idle SOM power {s['idle_mw'] / 1000:.2f} W")
            return s
        if s and s["state"] == 3:
            raise RuntimeError("the board found no program blob")
        time.sleep(1)
    raise RuntimeError("the board server did not report ready")


def run(rgb, seq):
    """rgb: 512 x 512 x 3 uint8. Returns (class map 128 x 128, numbers)."""
    assert rgb.shape == (512, 512, 3) and rgb.dtype == np.uint8
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "rgb.bin").write_bytes(np.ascontiguousarray(rgb).tobytes())
        t0 = time.perf_counter()
        rc, out = _xsdb(["scripts/demo_board.tcl", "run", t / "rgb.bin", seq, t / "cmap.bin", t / "mbox.bin"], 120)
        wall = (time.perf_counter() - t0) * 1000
        line = [x for x in out.splitlines() if x.startswith("TIMES")]
        if rc or not line:
            raise RuntimeError("demo_board.tcl failed:\n" + out[-2000:])
        up, wait, back = map(int, line[0].split()[1:])
        cm = np.frombuffer((t / "cmap.bin").read_bytes(), np.uint8).reshape(128, 128).copy()
        s = _parse((t / "mbox.bin").read_bytes())
    s.update(upload_ms=up, wait_ms=wait, readback_ms=back, xsdb_wall_ms=wall,
             accel_ms=s["cycles"] / CLK_MHZ / 1000, prep_ms=s["prep_us"] / 1000, ok=s["status"] == 2)
    return cm, s


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "boot":
        print(boot())
    elif cmd == "status":
        print(status())
    elif cmd == "run":
        from PIL import Image
        img = np.asarray(Image.open(sys.argv[2]).convert("RGB").resize((512, 512)))
        cm, s = run(img, int(time.time()) & 0x7FFFFFFF)
        print(s)
        print("classes:", np.bincount(cm.ravel(), minlength=19))

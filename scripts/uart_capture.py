#!/usr/bin/env python3
"""Capture the KR260 PS UART until a result line appears.

    python3 scripts/uart_capture.py /dev/ttyUSB1 build/uart.log "RESULT:"

Start it before loading the app (scripts/run_board.tcl). Only one program may
read the port at a time.
"""
import sys
import time

import serial


def main():
    port, out, end = sys.argv[1], sys.argv[2], sys.argv[3].encode()
    s = serial.Serial(port, 115200, timeout=0.5)
    s.reset_input_buffer()
    t0, buf = time.time(), b""
    with open(out, "wb") as f:
        while time.time() - t0 < 150:
            d = s.read(4096).replace(b"\x00", b"")    # line noise at board reset (NULs)
            if d:
                f.write(d)
                f.flush()
                buf += d
                if end in buf and buf.rstrip().endswith((b"PASS", b")")):
                    time.sleep(1)
                    f.write(s.read(4096))
                    break
    print(open(out, "rb").read().decode(errors="replace"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Send Tcl to a running Vivado that has sourced vivado_tcl_server.tcl.

    vtcl.py 'version -short'
    vtcl.py -f some_script.tcl
    echo 'get_projects' | vtcl.py
"""
import argparse
import socket
import sys


def run(script, host="127.0.0.1", port=9955, timeout=None):
    with socket.create_connection((host, port), timeout=timeout) as s:
        s.sendall(script.rstrip("\n").encode() + b"\n\x04\n")
        f = s.makefile("rb")
        status, n = f.readline().decode().split()
        return status, f.read(int(n)).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script", nargs="?")
    ap.add_argument("-f", "--file")
    ap.add_argument("-p", "--port", type=int, default=9955)
    a = ap.parse_args()
    if a.file:
        script = open(a.file).read()
    elif a.script is not None:
        script = a.script
    else:
        script = sys.stdin.read()
    status, out = run(script, port=a.port)
    print(out)
    sys.exit(0 if status == "OK" else 1)


if __name__ == "__main__":
    main()

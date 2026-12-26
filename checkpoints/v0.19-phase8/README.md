# v0.19, phase 8 (2026-12-26)

Second DDR read port, gap-free depthwise unit, 1024 MACs, PL clock 166.665 MHz. WNS +0.090 ns, WHS +0.010 ns;
85,093 LUT, 1031 DSP, 56 BRAM36, 64 URAM. Board (KR260): all 143 checks pass, 31.68 ms per 512 x 512 frame
(31.5 FPS), 31.0 FPS end to end, bit-exact on 16 real tiles, 5.35 W, 169 mJ per frame. UART log: uart_8.log.
Needs the phase 8 data blobs (new tile sizes).

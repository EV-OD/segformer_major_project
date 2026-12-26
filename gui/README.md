# Selfie demo GUI

Take a photo with the camera, or upload one, then press **Apply**. The photo runs
through SegFormer-B0 on three platforms, and the page shows the class maps side by
side. Under each map are its time, power and energy figures.

| Platform | Model | Timing | Power |
|---|---|---|---|
| PyTorch CPU | fp32 | median of 5 runs | Intel RAPL, CPU package |
| PyTorch CUDA | fp32 | median of ≥ 10 runs | nvidia-smi GPU + RAPL CPU package |
| KR260 accelerator | INT8 | one run on the board | INA260 on the K26 SOM 5 V supply |

The photo is centre-cropped to a square and resized to 512 × 512, the tile that the
accelerator's 137-layer program is built for. **Download collage** saves everything
as one PNG; each run is also kept in `data/demo/collages/`.

The model is the Cityscapes one: street scenes, 19 classes. On a selfie it finds
`person`, and labels the background with the closest street class (building,
vegetation, sky and so on).

## Run

1. Nothing to build: the bitstream, FSBL and board program come from
   `checkpoints/v0.19-phase8`. To use a board program you changed (server mode:
   `simple_test/src/demo_server.inc`), build it and copy it over the checkpoint's
   `simple_test.elf`:

   ```bash
   cd ~/projects/segformer_major_project && export LD_LIBRARY_PATH=/tools/Xilinx/2025.2/Vivado/lib/lnx64.o PATH=/tools/Xilinx/2025.2/Vitis/gnu/aarch64/lin/aarch64-none/bin:$PATH && ninja -C simple_test/build
   ```

2. Make sure `data/real/blob.bin` exists. If it doesn't, create it with
   `scripts/eval_real.py --prepare`. Its program and weights are what the board runs.

3. For CPU power, after each laptop boot:

   ```bash
   sudo chmod o+r /sys/class/powercap/intel-rapl:0/energy_uj
   ```

4. Start the app:

   ```bash
   cd ~/projects/segformer_major_project && HF_HOME=.venv/hf .venv-cuda/bin/python gui/selfie_app.py
   ```

5. Open <http://localhost:8765>. Browsers allow the camera only on `localhost` or HTTPS.

6. Press **Boot board** once. Booting takes about 40 s: it loads the bitstream, the
   FSBL, the app and the 3.6 MB program over JTAG, then measures idle power. The
   board keeps serving until it is reset. When the app starts, it checks whether a
   board server is already running.

## How the FPGA path works

- `gui/board.py` drives the board:
  - **boot:** runs `scripts/run_board.tcl` with the v0.19 checkpoint's bitstream,
    FSBL and `simple_test.elf`, plus `data/demo/blob.bin` and `data/demo/mailbox.bin`.
    - `data/demo/blob.bin` is `data/real/blob.bin` without its 16 tiles.
    - `data/demo/mailbox.bin` holds the magic word `SRVR` at 0x6400_0000.
  - **one image:** runs `scripts/demo_board.tcl run ...`.
- `simple_test` sees the mailbox magic and runs `demo_server()` instead of the tests:
  1. Loads the program once.
  2. Polls the mailbox, sampling idle power meanwhile.
  3. For each request: A53 input step (quantise + im2col), one accelerator start, then
     the 128 × 128 class map and the numbers go back to the mailbox.
- The PC writes only the mailbox's first cache line and the board only the second,
  so a cache flush on one side never overwrites the other side's words.
- Each image takes about 2.8 s end to end in this demo. Almost all of that is JTAG,
  a debug link, so it is shown separately and not counted in the FPGA's time:
  - upload of 768 KB: ~1.0 s;
  - xsdb start-up: ~1.3 s;
  - work on the board: about 6 ms input step + 31.7 ms accelerator (31.6 FPS).
- The page also shows 31.0 FPS for a video stream. That figure is measured by
  `simple_test` (32 frames, input step in parallel), not by the GUI.
- Checked with phase 8: a Cityscapes tile sent this way gives the INT8 model's class
  map on every pixel.

## Mailbox (0x6400_0000, 32-bit words)

| Word | Written by | Meaning |
|---|---|---|
| 0 | PC (boot) | magic `0x52565253` ("SRVR") |
| 1 | PC | request number (set after the RGB is at 0x6410_0000) |
| 16 | board | state: 0 starting, 1 ready, 2 busy, 3 no program |
| 17 | board | number of the last request finished |
| 18 / 19 / 20 | board | input step µs / accelerator cycles / STATUS |
| 21 / 22 / 23 | board | SOM power mW: idle / input step / accelerator |
| 24 / 25 / 26 / 27 | board | power samples / INA260 found / images served / layers |

Class map: 128 × 128 bytes at 0x6420_0000.

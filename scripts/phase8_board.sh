#!/bin/bash
# Phase 8: build and board test, one step at a time (~30 min for build, board connected for test):
#   scripts/phase8_board.sh build      synthesis, place, route, bitstream, XSA (staged, memory capped)
#   scripts/phase8_board.sh platform   new FSBL for the new PL clock, C programs rebuilt
#   scripts/phase8_board.sh test       load over JTAG, run every test, read the results back
# If "build" reports a negative WNS , lower the clock and build again (Vivado closed):
#   vivado -mode batch -nojournal -log build/set_clock.log -source scripts/set_clock.tcl -tclargs <MHz>
#   scripts/set_clock_sw.sh <actual kHz from build/set_clock.log>
# Back to phase 7: checkpoints/v0.18-phase7 (bitstream, FSBL and ELF; needs the phase 7 data blobs).
cd "$(dirname "$0")/.." || exit 1
T=/tools/Xilinx/2025.2
case $1 in
build)
    scripts/build_staged.sh || exit 1
    wns=$(grep -oP "^TIMING: WNS = \K[-0-9.]+" build/stage_route.log)
    awk "BEGIN{exit !($wns < 0)}" && { echo "timing NOT met (WNS $wns ns): do not use this bitstream, see the top of this script"; exit 1; }
    echo "timing met, WNS $wns ns" ;;
platform)
    $T/Vitis/bin/vitis -s scripts/update_platform.py || exit 1
    export LD_LIBRARY_PATH=$T/Vivado/lib/lnx64.o:$LD_LIBRARY_PATH PATH=$T/Vitis/gnu/aarch64/lin/aarch64-none/bin:$PATH
    ninja -C simple_test/build && ninja -C accel_demo/build ;;
test)
    log=build/uart_8.log
    python3 scripts/uart_capture.py "${UART:-/dev/ttyUSB1}" $log "RESULT:" 500 & cap=$!
    $T/Vitis/bin/xsdb scripts/run_board.tcl build/design_1_wrapper.bit \
        segformer_platform/export/segformer_platform/sw/boot/fsbl.elf simple_test/build/simple_test.elf \
        data/fc1/blob.bin 0x16000000 data/p52/blob.bin 0x18000000 data/p53/blob.bin 0x1A000000 \
        data/p54/blob.bin 0x1C000000 data/frame/blob.bin 0x50000000 data/real/blob.bin 0x60000000 || { kill $cap; exit 1; }
    wait $cap
    grep -aE "FAIL|RESULT|FPS|PL clock" $log
    $T/Vitis/bin/xsdb scripts/read_results.tcl && HF_HOME=$PWD/.venv/hf .venv/bin/python scripts/eval_real.py --evaluate | tail -n 5
    python3 scripts/perf_model.py $log | tail -n 12 ;;
*) sed -n '2,9p' "$0"; exit 1 ;;
esac

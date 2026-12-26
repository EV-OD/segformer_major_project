#!/bin/bash
# Low-memory build in three Vivado processes: scripts/build_staged.sh [synth|place|route]
# (the argument is the stage to start from, default synth). Vivado is held to MEM_MAX of RAM
# (default 8500M, the rest goes to swap) so the desktop stays usable. Logs: build/stage_*.log
cd "$(dirname "$0")/.." || exit 1
V=${VIVADO:-/tools/Xilinx/2025.2/Vivado/bin/vivado}
from=${1:-synth}; run=0
for s in synth place route; do
    [ "$s" = "$from" ] && run=1
    [ $run = 1 ] || continue
    systemd-run --user --scope --quiet -p MemoryMax="${MEM_MAX:-8500M}" nice -n 10 \
        "$V" -mode batch -nojournal -log build/stage_$s.log -source scripts/build_stage.tcl -tclargs $s > /dev/null 2>&1
    grep -q "^STAGE $s DONE" build/stage_$s.log || { echo "stage $s FAILED"; grep -E "^ERROR" build/stage_$s.log | head; exit 1; }
    echo "stage $s done"
    grep -E "^TIMING|^XSA|^BUILD" build/stage_$s.log
done

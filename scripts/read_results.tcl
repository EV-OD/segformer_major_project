# Read the board's class maps of simple_test group 30 (phase 5.6) back from DDR,
# through the PSU's AXI access (no CPU caches), after the app has finished:
#   /tools/Xilinx/2025.2/Vitis/bin/xsdb scripts/read_results.tcl [tiles]
# -> data/real/board_cmaps.bin (16 KB per tile), for scripts/eval_real.py --evaluate
set n [expr {[llength $argv] ? [lindex $argv 0] : 16}]
connect
targets -set -nocase -filter {name =~ "*PSU*"}
mrd -force -bin -file data/real/board_cmaps.bin 0x63000000 [expr {$n * 128 * 128 / 4}]
puts "read $n class maps -> data/real/board_cmaps.bin"
disconnect

# Load bitstream + FSBL + app on the KR260 over JTAG and start the app (same order as Vitis).
# The boot-mode override makes this reset boot in JTAG mode even when the switches select QSPI,
# so the factory U-Boot in flash does not start and interfere. Usage (from the project root):
#   /tools/Xilinx/2025.2/Vitis/bin/xsdb scripts/run_board.tcl build/design_1_wrapper.bit \
#       segformer_platform/export/segformer_platform/sw/boot/fsbl.elf simple_test/build/simple_test.elf
set bit  [lindex $argv 0]
set fsbl [lindex $argv 1]
set elf  [lindex $argv 2]
connect
after 1000
targets -set -nocase -filter {name =~ "*PSU*"}
mwr 0xffca0038 0x1ff
# boot mode override = JTAG for this reset, so the QSPI image (U-Boot) does not start
mwr 0xff5e0200 0x0100
rst -system
after 3000
targets -set -nocase -filter {name =~ "*PSU*"}
mwr 0xffca0038 0x1ff
targets -set -nocase -filter {name =~ "*PL*"}
fpga -file $bit
puts "PL programmed"
targets -set -nocase -filter {name =~ "*A53*#0"}
rst -processor -clear-registers
dow $fsbl
con
after 6000
stop
dow $elf
con
puts "app started"
after 1000
disconnect

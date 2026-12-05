# Load bitstream + FSBL + app on the KR260 over JTAG and start the app (same order as Vitis).
# The boot-mode override makes this reset boot in JTAG mode even when the switches select QSPI,
# so the factory U-Boot in flash does not start and interfere. Usage (from the project root):
#   /tools/Xilinx/2025.2/Vitis/bin/xsdb scripts/run_board.tcl build/design_1_wrapper.bit \
#       segformer_platform/export/segformer_platform/sw/boot/fsbl.elf simple_test/build/simple_test.elf
# Optional further arguments: pairs of a data file and the DDR address to load it
# to after the FSBL (e.g. data/fc1/blob.bin 0x16000000 data/p52/blob.bin 0x18000000
# for simple_test groups 24 and 26).
set bit  [lindex $argv 0]
set fsbl [lindex $argv 1]
set elf  [lindex $argv 2]
set datas [lrange $argv 3 end]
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
# DDR keeps (decaying) data across the system reset: clear the magic word of
# every simple_test data blob, so a blob from an earlier run is never taken for
# a loaded one (groups 24, 26-30 then skip)
foreach a {0x16000000 0x18000000 0x1A000000 0x1C000000 0x50000000 0x60000000 0x64000000} {
    mwr $a 0
}
foreach {data daddr} $datas {
    dow -data $data $daddr
    puts "data [file size $data] bytes -> $daddr"
}
dow $elf
con
puts "app started"
after 1000
disconnect

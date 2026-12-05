# PC side of the selfie demo server (simple_test/src/demo_server.inc), over JTAG through
# the PSU's AXI access while the app runs. Used by gui/selfie_app.py:
#   xsdb scripts/demo_board.tcl status <mbox.bin>
#   xsdb scripts/demo_board.tcl run <rgb.bin> <request number> <cmap.bin> <mbox.bin>
# status: the mailbox (32 words) -> mbox.bin
# run:    512 x 512 RGB -> 0x64100000, request number -> word 1, wait for word 17 to
#         match, then the class map (128 x 128) -> cmap.bin and the mailbox -> mbox.bin.
#         Prints "TIMES <upload ms> <wait ms> <readback ms>".
set mode [lindex $argv 0]
connect
targets -set -nocase -filter {name =~ "*PSU*"}
if {$mode eq "status"} {
    mrd -force -bin -file [lindex $argv 1] 0x64000000 32
    disconnect
    exit
}
set rgb  [lindex $argv 1]
set seq  [lindex $argv 2]
set cmap [lindex $argv 3]
set mbox [lindex $argv 4]
set t0 [clock milliseconds]
mwr -force -bin -file $rgb 0x64100000 [expr {512 * 512 * 3 / 4}]
set t1 [clock milliseconds]
mwr -force 0x64000004 $seq
set ok 0
for {set i 0} {$i < 3000} {incr i} {
    if {[mrd -force -value 0x64000044] == $seq} { set ok 1; break }
    after 10
}
set t2 [clock milliseconds]
if {!$ok} { puts "TIMEOUT"; disconnect; exit 1 }
mrd -force -bin -file $cmap 0x64200000 [expr {128 * 128 / 4}]
mrd -force -bin -file $mbox 0x64000000 32
set t3 [clock milliseconds]
puts "TIMES [expr {$t1 - $t0}] [expr {$t2 - $t1}] [expr {$t3 - $t2}]"
disconnect

# Phase 3.5 block design changes (run once, Vivado closed):
#   vivado -mode batch -nojournal -log build/bd_phase3_5.log -source scripts/bd_phase3_5.tcl
#
#  1. dm_fifo (MM2S -> S2MM loopback) removed: axi_datamover_0/M_AXIS_MM2S -> dm_cmd/s_axis_load
#     (page writer), dm_cmd/m_axis_store (page reader) -> axi_datamover_0/S_AXIS_S2MM
#  2. dm_cmd pw_* / pr_* -> page_mem port A; dm_cmd/dm_done2 (STORE finished) -> page_table
#  3. module references refreshed (dm_cmd, page_mem, router_b, engines, loop_gen, page_table)
# The block design is backed up to build/phase3_5_backup/ first.
set root [file normalize [file dirname [info script]]/..]
set bdir $root/segformer_major_project.srcs/sources_1/bd/design_1
file mkdir $root/build/phase3_5_backup
file delete -force $root/build/phase3_5_backup/design_1
file copy -force $bdir $root/build/phase3_5_backup/design_1

open_project $root/segformer_major_project.xpr
open_bd_design [get_files design_1.bd]
update_module_reference [get_ips -filter {IPDEF =~ "xilinx.com:module_ref:*"}]

proc jn {src dst} {
    set d [get_bd_pins $dst]
    set n [get_bd_nets -quiet -of_objects $d]
    if {$n ne ""} { disconnect_bd_net $n $d }
    connect_bd_net [get_bd_pins $src] $d
}
proc ji {a b} {
    foreach p [list $a $b] {
        set n [get_bd_intf_nets -quiet -of_objects [get_bd_intf_pins $p]]
        if {$n ne ""} { delete_bd_objs $n }
    }
    connect_bd_intf_net [get_bd_intf_pins $a] [get_bd_intf_pins $b]
}

# 1. streams straight to / from dm_cmd
delete_bd_objs [get_bd_cells dm_fifo]
ji axi_datamover_0/M_AXIS_MM2S dm_cmd/s_axis_load
ji dm_cmd/m_axis_store axi_datamover_0/S_AXIS_S2MM

# 2. page writer / reader on page_mem port A, STORE completion to the page table
foreach s {pw_en pw_page pw_addr pw_data pr_en pr_page pr_addr} { jn dm_cmd/$s page_mem/$s }
jn page_mem/pr_data dm_cmd/pr_data
jn dm_cmd/dm_done2      page_table/dm_done2
jn dm_cmd/dm_done2_page page_table/dm_done2_page

foreach n [get_bd_nets] {
    if {[llength [get_bd_pins -quiet -of_objects $n]] + [llength [get_bd_ports -quiet -of_objects $n]] < 2} {
        puts "PHASE35: deleting dangling net $n"; delete_bd_objs $n
    }
}
foreach n [get_bd_intf_nets] {
    if {[llength [get_bd_intf_pins -quiet -of_objects $n]] + [llength [get_bd_intf_ports -quiet -of_objects $n]] < 2} {
        puts "PHASE35: deleting dangling interface net $n"; delete_bd_objs $n
    }
}

validate_bd_design
foreach c {layer_seq loop_gen loop_gen_1 engine engine_1 router_b page_mem page_table dm_cmd axi_datamover_0} {
    foreach p [get_bd_pins -of_objects [get_bd_cells $c]] {
        if {[get_property DIR $p] eq "I" && [get_bd_nets -quiet -of_objects $p] eq "" &&
            [catch {get_bd_intf_pins -quiet -of_objects $p} ip] == 0 && $ip eq ""} {
            puts "PHASE35: unconnected input $p"
        }
    }
}
foreach i {axi_datamover_0/M_AXIS_MM2S axi_datamover_0/S_AXIS_S2MM dm_cmd/s_axis_load dm_cmd/m_axis_store} {
    puts "PHASE35: $i <-> [get_bd_intf_nets -quiet -of_objects [get_bd_intf_pins $i]]"
}
save_bd_design
close_project
puts "PHASE35: DONE"

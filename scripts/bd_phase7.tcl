# Phase 7 block design update (run once, Vivado closed):
#   vivado -mode batch -nojournal -log build/bd_phase7.log -source scripts/bd_phase7.tcl
# 32 x 32 matmul array, 64 KB pages, 256-bit engine 1 ports: refresh the module references (widths)
# and connect the one new net, loop_gen_1/eng_arg2 -> engine_1/eng_arg2 (CONV geometry).
set root [file normalize [file dirname [info script]]/..]
open_project $root/segformer_major_project.xpr
update_compile_order -fileset sources_1
open_bd_design [get_files design_1.bd]
update_module_reference [get_ips -filter {IPDEF =~ "xilinx.com:module_ref:*"}]
if {[get_bd_nets -quiet -of_objects [get_bd_pins engine_1/eng_arg2]] eq ""} {
    connect_bd_net [get_bd_pins loop_gen_1/eng_arg2] [get_bd_pins engine_1/eng_arg2]
}
validate_bd_design
# every pin of the custom blocks must still be connected, with equal widths on both sides
set bad 0
foreach c {layer_seq loop_gen loop_gen_1 page_table dm_cmd router_b engine engine_1 page_mem} {
    foreach p [get_bd_pins -of_objects [get_bd_cells $c] -filter {DIR == I && INTF == FALSE}] {
        set n [get_bd_nets -quiet -of_objects $p]
        if {$n eq ""} { puts "PHASE7: open input $p"; incr bad; continue }
        set w [expr {[get_property LEFT $p] eq "" ? 0 : [get_property LEFT $p]}]
        foreach d [get_bd_pins -quiet -of_objects $n -filter {DIR == O}] {
            set dw [expr {[get_property LEFT $d] eq "" ? 0 : [get_property LEFT $d]}]
            if {$dw != $w} { puts "PHASE7: width $d \[$dw:0\] -> $p \[$w:0\]"; incr bad }
        }
    }
    foreach p [get_bd_intf_pins -of_objects [get_bd_cells $c]] {
        if {[get_bd_intf_nets -quiet -of_objects $p] eq ""} { puts "PHASE7: open interface $p"; incr bad }
    }
}
save_bd_design
close_project
puts "PHASE7: DONE, $bad problems"

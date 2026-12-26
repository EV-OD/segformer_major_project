# Phase 6.1 - 6.3 block design update (run once, Vivado closed):
#   vivado -mode batch -nojournal -log build/bd_phase6_1.log -source scripts/bd_phase6_1.tcl
# 16 x 32 matmul array, UPADD in the upsample unit, chained second inputs: refresh the
# module references and connect the one new net, loop_gen/eng_arg2 -> engine/eng_arg2.
set root [file normalize [file dirname [info script]]/..]
open_project $root/segformer_major_project.xpr
update_compile_order -fileset sources_1
open_bd_design [get_files design_1.bd]
update_module_reference [get_ips -filter {IPDEF =~ "xilinx.com:module_ref:*"}]
if {[get_bd_nets -quiet -of_objects [get_bd_pins engine/eng_arg2]] eq ""} {
    connect_bd_net [get_bd_pins loop_gen/eng_arg2] [get_bd_pins engine/eng_arg2]
}
validate_bd_design
save_bd_design
close_project
puts "PHASE61: DONE"

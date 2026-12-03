# Phase 4.3 block design update (run once, Vivado closed):
#   vivado -mode batch -nojournal -log build/bd_phase4_3.log -source scripts/bd_phase4_3.tcl
# engine_1 (seg_accel_engine_mm) gains the depthwise 3 x 3 unit rtl/seg_accel_dw.v -> add the
# file to the project and refresh the module references; no new cells or nets.
set root [file normalize [file dirname [info script]]/..]
open_project $root/segformer_major_project.xpr
if {[get_files -quiet $root/rtl/seg_accel_dw.v] eq ""} { add_files -norecurse $root/rtl/seg_accel_dw.v }
update_compile_order -fileset sources_1
open_bd_design [get_files design_1.bd]
update_module_reference [get_ips -filter {IPDEF =~ "xilinx.com:module_ref:*"}]
validate_bd_design
save_bd_design
close_project
puts "PHASE43: DONE"

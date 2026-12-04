# Phase 5.2 block design update (run once, Vivado closed):
#   vivado -mode batch -nojournal -log build/bd_phase5_2.log -source scripts/bd_phase5_2.tcl
# engine (seg_accel_engine, engine 0) gains the LayerNorm unit rtl/seg_accel_ln.v with its
# rsqrt table rtl/seg_accel_rsqrt_rom.v -> add the files and refresh the module references;
# no new cells or nets.
set root [file normalize [file dirname [info script]]/..]
open_project $root/segformer_major_project.xpr
foreach f {seg_accel_ln.v seg_accel_rsqrt_rom.v} {
    if {[get_files -quiet $root/rtl/$f] eq ""} { add_files -norecurse $root/rtl/$f }
}
update_compile_order -fileset sources_1
open_bd_design [get_files design_1.bd]
update_module_reference [get_ips -filter {IPDEF =~ "xilinx.com:module_ref:*"}]
validate_bd_design
save_bd_design
close_project
puts "PHASE52: DONE"

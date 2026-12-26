# Low-memory build: everything in ONE Vivado process (no launch_runs child processes,
# no per-IP out-of-context runs). Slower than the normal flow but needs about 1-1.5 GB
# less memory at peak. Run from the project root with the Vivado GUI closed:
#   vivado -mode batch -nojournal -log build/vivado_build.log -source scripts/build_lowmem.tcl
# Outputs: build/design_1_wrapper.bit, build/*.rpt, design_1_wrapper.xsa

set root [file normalize [file dirname [info script]]/..]
cd $root
file mkdir build
open_project segformer_major_project.xpr
# fewer threads, less memory (VIVADO_THREADS overrides)
set_param general.maxThreads [expr {[info exists ::env(VIVADO_THREADS)] ? $::env(VIVADO_THREADS) : 2}]
set bd_file [get_files design_1.bd]

# custom RTL is added as module references: re-read the current sources
open_bd_design $bd_file
set refs [get_ips -quiet -filter {IPDEF =~ "xilinx.com:module_ref:*"}]
if {[llength $refs]} { update_module_reference $refs }
validate_bd_design
save_bd_design
close_bd_design [current_bd_design]

# global synthesis: block design IP is synthesized together with the top level.
# reset_target makes every IP regenerate, so desc_rom reloads rtl/mem/desc_rom.coe
set bd [get_files design_1.bd]
set_property synth_checkpoint_mode None $bd
reset_target all $bd
generate_target all $bd

set wrapper [lindex [get_files -quiet *design_1_wrapper.v] 0]
if {$wrapper eq ""} {
    set wrapper [make_wrapper -files $bd -top]
    add_files -norecurse $wrapper
}
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1

puts "STEP synth_design"
synth_design -top design_1_wrapper -part xck26-sfvc784-2LV-c
report_utilization -file build/utilization_synth.rpt

puts "STEP opt_design"
opt_design
puts "STEP place_design"
place_design
puts "STEP phys_opt_design"
phys_opt_design
puts "STEP route_design"
route_design

report_timing_summary -file build/timing_summary.rpt
report_utilization    -file build/utilization.rpt
report_utilization    -hierarchical -hierarchical_depth 3 -file build/utilization_hier.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -hold]]
puts "TIMING: WNS = $wns ns, WHS = $whs ns"

puts "STEP write_bitstream"
write_bitstream -force build/design_1_wrapper.bit
write_checkpoint -force build/design_1_routed.dcp

puts "STEP write_hw_platform"
if {[catch {write_hw_platform -fixed -include_bit -force -file design_1_wrapper.xsa} e]} {
    puts "XSA EXPORT FAILED: $e"
} else {
    puts "XSA: $root/design_1_wrapper.xsa"
}
puts "BUILD DONE"
exit 0

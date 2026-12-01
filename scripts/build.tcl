# Project-mode batch build (launch_runs, one IP run per process). Needs ~10+ GB free RAM;
# on this 11 GB laptop use scripts/build_lowmem.tcl instead.
#   systemd-run --user --scope -p MemoryMax=6G vivado -mode batch -source scripts/build.tcl
#     vivado -mode batch -nojournal -log build/vivado_build.log -source scripts/build.tcl
# (run from the project root; the GUI must be closed)

set root [file normalize [file dirname [info script]]/..]
cd $root
file mkdir build
open_project segformer_major_project.xpr

# make sure the block design wrapper is the top
set bd [get_files design_1.bd]
set wrapper [lindex [get_files -quiet *design_1_wrapper.v] 0]
if {$wrapper eq ""} {
    set wrapper [make_wrapper -files $bd -top]
    add_files -norecurse $wrapper
}
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1

# generate output products and synthesize every IP one at a time
generate_target all $bd
reset_run synth_1
launch_runs impl_1 -to_step write_bitstream -jobs 1
wait_on_run impl_1

set st [get_property STATUS [get_runs impl_1]]
puts "BUILD STATUS: synth_1=[get_property STATUS [get_runs synth_1]] impl_1=$st"
if {![string match "*write_bitstream Complete*" $st]} {
    puts "BUILD FAILED"
    exit 1
}

open_run impl_1
report_timing_summary -file build/timing_summary.rpt
report_utilization    -file build/utilization.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
puts "WNS = $wns ns"

write_hw_platform -fixed -include_bit -force design_1_wrapper.xsa
puts "XSA: $root/design_1_wrapper.xsa"
exit 0

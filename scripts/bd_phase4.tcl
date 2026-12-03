# Phase 4.1 block design change (run once, Vivado closed):
#   vivado -mode batch -nojournal -log build/bd_phase4.log -source scripts/bd_phase4.tcl
#
# engine_1: module reference seg_accel_engine -> seg_accel_engine_mm (vector unit +
# 16 x 16 INT8 matmul unit, same ports). A cell cannot change its module, so the
# cell is re-created with the same name and every net reconnected by pin name.
# The block design is backed up to build/phase4_backup/ first.
set root [file normalize [file dirname [info script]]/..]
set bdir $root/segformer_major_project.srcs/sources_1/bd/design_1
file mkdir $root/build/phase4_backup
file delete -force $root/build/phase4_backup/design_1
file copy -force $bdir $root/build/phase4_backup/design_1

open_project $root/segformer_major_project.xpr
foreach f {seg_accel_engine_mm.v seg_accel_mm.v} {
    if {[get_files -quiet $root/rtl/$f] eq ""} { add_files -norecurse $root/rtl/$f }
}
update_compile_order -fileset sources_1
open_bd_design [get_files design_1.bd]
update_module_reference [get_ips -filter {IPDEF =~ "xilinx.com:module_ref:*"}]

# remember the connections of engine_1
set nets {}
foreach p [get_bd_pins -of_objects [get_bd_cells engine_1]] {
    set n [get_bd_nets -quiet -of_objects $p]
    if {$n ne ""} { lappend nets [list [get_property NAME $p] $n] }
}
set inets {}
foreach p [get_bd_intf_pins -of_objects [get_bd_cells engine_1]] {
    set o [lindex [lsearch -all -inline -not [get_bd_intf_pins -of_objects [get_bd_intf_nets -of_objects $p]] $p] 0]
    if {$o ne ""} { lappend inets [list [get_property NAME $p] $o] }
}
puts "PHASE4: engine_1 had [llength $nets] nets and [llength $inets] interface connections"

delete_bd_objs [get_bd_cells engine_1]
create_bd_cell -type module -reference seg_accel_engine_mm engine_1
foreach pn $nets {
    lassign $pn pin net
    if {[get_bd_nets -quiet $net] eq ""} { puts "PHASE4: net $net is gone"; continue }
    connect_bd_net -net $net [get_bd_pins engine_1/$pin]
}
foreach pc $inets {
    lassign $pc pin other
    connect_bd_intf_net [get_bd_intf_pins engine_1/$pin] [get_bd_intf_pins $other]
}

validate_bd_design
foreach p [get_bd_pins -of_objects [get_bd_cells engine_1]] {
    puts "PHASE4: engine_1/[get_property NAME $p] <- [get_bd_nets -quiet -of_objects $p]"
}
foreach p [get_bd_intf_pins -of_objects [get_bd_cells engine_1]] {
    puts "PHASE4: engine_1/[get_property NAME $p] <-> [get_bd_intf_nets -quiet -of_objects $p]"
}
save_bd_design
close_project
puts "PHASE4: DONE"

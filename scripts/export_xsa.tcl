# Export the XSA (with bitstream) from the routed checkpoint written by build_lowmem.tcl.
#   vivado -mode batch -nojournal -log build/export_xsa.log -source scripts/export_xsa.tcl
set root [file normalize [file dirname [info script]]/..]
cd $root
open_checkpoint build/design_1_routed.dcp
write_hw_platform -fixed -include_bit -force -file design_1_wrapper.xsa
puts "XSA: $root/design_1_wrapper.xsa"
exit 0

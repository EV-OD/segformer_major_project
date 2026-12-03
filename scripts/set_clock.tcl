# Set the PL clock pl_clk0 (phase 4.4), run once with Vivado closed:
#   vivado -mode batch -nojournal -log build/set_clock.log -source scripts/set_clock.tcl -tclargs 150
# Every block of design_1 runs on pl_clk0; the software reads the frequency it
# needs for microseconds from SEG_CLK_KHZ (driver) / CLK_KHZ (simple_test).
# Then rebuild, export the XSA and run scripts/update_platform.py (new FSBL).
set root [file normalize [file dirname [info script]]/..]
set mhz [lindex $argv 0]
open_project $root/segformer_major_project.xpr
open_bd_design [get_files design_1.bd]
set ps [get_bd_cells zynq_ultra_ps_e_0]
set_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $mhz $ps
validate_bd_design
puts "CLOCK: requested $mhz MHz, actual [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ $ps] MHz,\
      pl_clk0 FREQ_HZ [get_property CONFIG.FREQ_HZ [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]]"
save_bd_design
close_project

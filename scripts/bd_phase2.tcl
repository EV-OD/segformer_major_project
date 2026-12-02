# Phase 2 block design changes (run once, Vivado closed):
#   vivado -mode batch -nojournal -log build/bd_phase2.log -source scripts/bd_phase2.tcl
#
#  1. re-package seg_accel_regs as v2 (new ports wdt_limit, prog_we/addr/wdata; 8-bit AXI address)
#  2. desc_rom: Single Port ROM -> Simple Dual Port RAM
#       port A (write) <- seg_accel_regs PROG_* registers
#       port B (read)  -> layer_seq, still 2-cycle latency, still initialised from desc_rom.coe
#  3. seg_accel_regs/wdt_limit -> loop_gen/wdt_limit
#  4. refresh the module references (engine, loop_gen, dm_cmd changed)
set root [file normalize [file dirname [info script]]/..]
set xml  $root/ip_repo/seg_accel_regs_1_0/component.xml

# --- 1. re-package the register IP --------------------------------------------
create_project -in_memory -part xck26-sfvc784-2LV-c
ipx::edit_ip_in_project -upgrade true -name regs_edit -directory $root/build/regs_edit $xml
set core [ipx::current_core]
ipx::merge_project_changes files $core
ipx::merge_project_changes hdl_parameters $core
ipx::merge_project_changes ports $core
set_property value 8 [ipx::get_user_parameters C_S00_AXI_ADDR_WIDTH -of_objects $core]
set_property value 8 [ipx::get_hdl_parameters  C_S00_AXI_ADDR_WIDTH -of_objects $core]
# the packager may infer a reset interface on soft_reset again; it is a plain output
foreach bi [ipx::get_bus_interfaces -of_objects $core] {
    set pm [ipx::get_port_maps -of_objects $bi]
    if {[llength $pm] == 1 && [get_property physical_name $pm] eq "soft_reset"} {
        puts "PHASE2: removing inferred interface [get_property name $bi] on soft_reset"
        ipx::remove_bus_interface [get_property name $bi] $core
    }
}
set_property core_revision [expr {[get_property core_revision $core] + 1}] $core
ipx::update_checksums $core
ipx::check_integrity $core
ipx::save_core $core
puts "PHASE2: seg_accel_regs re-packaged, revision [get_property core_revision $core],\
      ports: [lsort [get_property name [ipx::get_ports -of_objects $core]]]"
close_project
catch {close_project}

# --- 2..4. block design -----------------------------------------------------------
open_project $root/segformer_major_project.xpr
update_ip_catalog -rebuild
open_bd_design [get_files design_1.bd]

upgrade_ip [get_bd_cells seg_accel_regs_0]
puts "PHASE2: seg_accel_regs_0 C_S00_AXI_ADDR_WIDTH = [get_property CONFIG.C_S00_AXI_ADDR_WIDTH [get_bd_cells seg_accel_regs_0]]"

update_module_reference [get_ips {design_1_layer_seq_0 design_1_loop_gen_0 design_1_page_table_0 \
                                  design_1_dm_cmd_0 design_1_router_b_0 design_1_engine_0}]

# desc_rom -> Simple Dual Port RAM (old port A nets removed first, then re-made)
foreach p {douta addra ena} {
    set n [get_bd_nets -quiet -of_objects [get_bd_pins desc_rom/$p]]
    if {$n ne ""} { delete_bd_objs $n }
}
set_property -dict [list \
    CONFIG.Memory_Type {Simple_Dual_Port_RAM} \
    CONFIG.Write_Width_A {256} CONFIG.Write_Depth_A {256} \
    CONFIG.Read_Width_B {256} \
    CONFIG.Enable_A {Always_Enabled} \
    CONFIG.Enable_B {Use_ENB_Pin} \
    CONFIG.Register_PortA_Output_of_Memory_Primitives {false} \
    CONFIG.Register_PortB_Output_of_Memory_Primitives {true} \
    CONFIG.Operating_Mode_A {NO_CHANGE} \
    CONFIG.Load_Init_File {true} \
    CONFIG.Fill_Remaining_Memory_Locations {true} \
    CONFIG.Remaining_Memory_Locations {0} \
] [get_bd_cells desc_rom]

connect_bd_net [get_bd_pins seg_accel_regs_0/prog_we]    [get_bd_pins desc_rom/wea]
connect_bd_net [get_bd_pins seg_accel_regs_0/prog_addr]  [get_bd_pins desc_rom/addra]
connect_bd_net [get_bd_pins seg_accel_regs_0/prog_wdata] [get_bd_pins desc_rom/dina]
connect_bd_net [get_bd_pins layer_seq/rom_en]   [get_bd_pins desc_rom/enb]
connect_bd_net [get_bd_pins layer_seq/rom_addr] [get_bd_pins desc_rom/addrb]
connect_bd_net [get_bd_pins desc_rom/doutb]     [get_bd_pins layer_seq/rom_dout]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins desc_rom/clkb]

connect_bd_net [get_bd_pins seg_accel_regs_0/wdt_limit] [get_bd_pins loop_gen/wdt_limit]

validate_bd_design
puts "PHASE2: desc_rom [get_property CONFIG.Memory_Type [get_bd_cells desc_rom]],\
      B latency regs [get_property CONFIG.Register_PortB_Output_of_Memory_Primitives [get_bd_cells desc_rom]],\
      coe [get_property CONFIG.Coe_File [get_bd_cells desc_rom]]"
foreach p {desc_rom/wea desc_rom/addra desc_rom/dina desc_rom/enb desc_rom/addrb desc_rom/doutb desc_rom/clka desc_rom/clkb loop_gen/wdt_limit} {
    puts "PHASE2: $p <- [get_bd_nets -of_objects [get_bd_pins $p]]"
}
save_bd_design
close_project
puts "PHASE2: DONE"

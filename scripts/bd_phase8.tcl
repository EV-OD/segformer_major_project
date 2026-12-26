# Phase 8 block design update (run once, Vivado closed):
#   vivado -mode batch -nojournal -log build/bd_phase8.log -source scripts/bd_phase8.tcl
# Second LOAD path: axi_datamover_1 (MM2S only) between dm_cmd and the DDR. Every DataMover
# channel gets its own PS port, each on another DDR controller port, without a SmartConnect:
#   axi_datamover_0 MM2S -> HP0, axi_datamover_1 MM2S -> HP1, axi_datamover_0 S2MM -> HP3.
# smartconnect_data goes away; the CPU reaches the three BRAM controllers over smartconnect_ctrl.
set root [file normalize [file dirname [info script]]/..]
open_project $root/segformer_major_project.xpr
if {[get_files -quiet seg_accel_dm_load.v] eq ""} { add_files -norecurse $root/rtl/seg_accel_dm_load.v }
update_compile_order -fileset sources_1
open_bd_design [get_files design_1.bd]
update_module_reference [get_ips -filter {IPDEF =~ "xilinx.com:module_ref:*"}]
set clk [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]
set rstn [get_bd_pins proc_sys_reset_0/peripheral_aresetn]
if {[get_bd_cells -quiet axi_datamover_1] eq ""} {
    set ps [get_bd_cells zynq_ultra_ps_e_0]
    set_property -dict [list CONFIG.PSU__USE__S_AXI_GP3 1 CONFIG.PSU__SAXIGP3__DATA_WIDTH 128 \
                             CONFIG.PSU__USE__S_AXI_GP5 1 CONFIG.PSU__SAXIGP5__DATA_WIDTH 128] $ps
    connect_bd_net $clk [get_bd_pins zynq_ultra_ps_e_0/saxihp1_fpd_aclk] [get_bd_pins zynq_ultra_ps_e_0/saxihp3_fpd_aclk]

    delete_bd_objs [get_bd_cells smartconnect_data]
    delete_bd_objs [get_bd_intf_nets -quiet -filter {NAME =~ "*smartconnect_data*" || NAME == "smartconnect_ctrl_M01_AXI"}]
    set_property CONFIG.NUM_MI 4 [get_bd_cells smartconnect_ctrl]
    foreach {m c} {M01 act M02 wgt M03 out} {
        connect_bd_intf_net [get_bd_intf_pins smartconnect_ctrl/${m}_AXI] [get_bd_intf_pins ${c}_bram_ctrl/S_AXI]
    }

    set dm [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_datamover:5.1 axi_datamover_1]
    set_property -dict [list CONFIG.c_addr_width 64 CONFIG.c_enable_s2mm 0 CONFIG.c_dummy 1 \
        CONFIG.c_m_axi_mm2s_data_width 128 CONFIG.c_m_axis_mm2s_tdata_width 128 CONFIG.c_mm2s_btt_used 23 \
        CONFIG.c_mm2s_burst_size 64 CONFIG.c_mm2s_include_sf false] $dm
    connect_bd_net $clk [get_bd_pins axi_datamover_1/m_axi_mm2s_aclk] [get_bd_pins axi_datamover_1/m_axis_mm2s_cmdsts_aclk]
    connect_bd_net $rstn [get_bd_pins axi_datamover_1/m_axi_mm2s_aresetn] [get_bd_pins axi_datamover_1/m_axis_mm2s_cmdsts_aresetn]
    connect_bd_intf_net [get_bd_intf_pins dm_cmd/m_axis_mm2s1_cmd] [get_bd_intf_pins axi_datamover_1/S_AXIS_MM2S_CMD]
    connect_bd_intf_net [get_bd_intf_pins axi_datamover_1/M_AXIS_MM2S_STS] [get_bd_intf_pins dm_cmd/s_axis_mm2s1_sts]
    connect_bd_intf_net [get_bd_intf_pins axi_datamover_1/M_AXIS_MM2S] [get_bd_intf_pins dm_cmd/s_axis_load1]
    foreach p {en page addr data} { connect_bd_net [get_bd_pins dm_cmd/pw1_$p] [get_bd_pins page_mem/pw1_$p] }

    foreach {m s} {axi_datamover_0/M_AXI_MM2S HP0 axi_datamover_1/M_AXI_MM2S HP1 axi_datamover_0/M_AXI_S2MM HP3} {
        connect_bd_intf_net [get_bd_intf_pins $m] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_${s}_FPD]
    }
    # addresses: the CPU windows as before, DDR (low and high) for the DataMovers
    foreach {c off rng} {act 0xA1000000 256K wgt 0xA1200000 128K out 0xA1400000 128K} {
        assign_bd_address -force -offset $off -range $rng -target_address_space [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] \
            [get_bd_addr_segs ${c}_bram_ctrl/S_AXI/Mem0]
    }
    foreach {sp gp hp} {axi_datamover_0/Data_MM2S 2 HP0 axi_datamover_1/Data_MM2S 3 HP1 axi_datamover_0/Data_S2MM 5 HP3} {
        foreach {seg off rng} {DDR_LOW 0x0 2G DDR_HIGH 0x800000000 32G} {
            assign_bd_address -force -offset $off -range $rng -target_address_space [get_bd_addr_spaces $sp] \
                [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP$gp/${hp}_$seg]
        }
    }
}
validate_bd_design
# every pin of the custom blocks and DataMovers must be connected, with equal widths on both sides
set bad 0
foreach c {layer_seq loop_gen loop_gen_1 page_table dm_cmd router_b engine engine_1 page_mem axi_datamover_0 axi_datamover_1} {
    foreach p [get_bd_pins -of_objects [get_bd_cells $c] -filter {DIR == I && INTF == FALSE}] {
        set n [get_bd_nets -quiet -of_objects $p]
        if {$n eq ""} { puts "PHASE8: open input $p"; incr bad; continue }
        set w [expr {[get_property LEFT $p] eq "" ? 0 : [get_property LEFT $p]}]
        foreach d [get_bd_pins -quiet -of_objects $n -filter {DIR == O}] {
            set dw [expr {[get_property LEFT $d] eq "" ? 0 : [get_property LEFT $d]}]
            if {$dw != $w} { puts "PHASE8: width $d \[$dw:0\] -> $p \[$w:0\]"; incr bad }
        }
    }
    foreach p [get_bd_intf_pins -of_objects [get_bd_cells $c]] {
        if {[get_bd_intf_nets -quiet -of_objects $p] eq ""} { puts "PHASE8: open interface $p"; incr bad }
    }
}
foreach s [get_bd_addr_segs -of_objects [get_bd_addr_spaces]] {
    if {[get_property OFFSET $s] ne ""} { puts "PHASE8: [get_property PATH $s] [get_property OFFSET $s] [get_property RANGE $s]" }
}
save_bd_design
close_project
puts "PHASE8: DONE, $bad problems"

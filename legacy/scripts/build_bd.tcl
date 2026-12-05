# Build the outer-shell block design (docs/ARCHITECTURE.md §2-3, accel_shell_arch.svg).
# Run in the open project:  source scripts/build_bd.tcl
# Rebuilds design_1 from scratch each time: hand edits to the BD are lost.
#
# design_1
#   zynq_ultra_ps_e_0, proc_sys_reset_0, smartconnect_ctrl, smartconnect_data,
#   irq_concat (+ irq_zero)
#   seg_accel                      <- the accelerator shell (hierarchy)
#     axi_regfile                  AXI4-Lite register file, irq, core reset
#     desc_rom                     layer descriptor ROM (xpm_memory_sprom)
#     control_unit/                layer_seq, loop_gen, page_table
#     data_mover                   AXI4 masters m_axi_rd / m_axi_wr
#     router_a, router_b           buffer port muxes
#     onchip_buffers/              act_buf (BRAM), wgt_buf (URAM), out_buf (BRAM)
#     compute_engine               placeholder engine
# Buffer ports are BRAM interfaces; command / status signals are plain nets.

set proj_dir [file normalize [file dirname [info script]]/..]
set bd_name  design_1

# ---------------- sources ----------------
foreach f [get_files -quiet -of [get_filesets sources_1] $proj_dir/rtl/*] {
    if {![file exists $f]} { remove_files $f }
}
set rtl_files [glob $proj_dir/rtl/*.v]
lappend rtl_files $proj_dir/rtl/mem/desc_rom.mem
foreach f $rtl_files {
    if {[get_files -quiet -of [get_filesets sources_1] $f] eq ""} { add_files -norecurse -fileset sources_1 $f }
}
foreach f [glob $proj_dir/sim/*.v] {
    if {[get_files -quiet -of [get_filesets sim_1] $f] eq ""} { add_files -norecurse -fileset sim_1 $f }
}
set_property top tb_seg_accel_shell [get_filesets sim_1]
update_compile_order -fileset sources_1

# ---------------- open / clear the BD ----------------
set bd_file [get_files -quiet $bd_name.bd]
if {$bd_file eq ""} {
    create_bd_design $bd_name
} else {
    open_bd_design $bd_file
    current_bd_instance /
    delete_bd_objs -quiet [get_bd_intf_nets] [get_bd_nets] [get_bd_cells] [get_bd_ports] [get_bd_intf_ports]
}

proc net {args} { connect_bd_net {*}[lmap p $args {get_bd_pins $p}] }
proc inet {a b} { connect_bd_intf_net [get_bd_intf_pins $a] [get_bd_intf_pins $b] }
proc mref {name module {params {}}} {
    set c [create_bd_cell -type module -reference $module $name]
    if {[llength $params]} { set_property -dict $params $c }
    return $c
}

# =====================================================================
# Platform: PS, reset, SmartConnects, interrupt concat
# =====================================================================
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 zynq_ultra_ps_e_0]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0              1   \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH         32  \
    CONFIG.PSU__USE__M_AXI_GP1              0   \
    CONFIG.PSU__USE__M_AXI_GP2              0   \
    CONFIG.PSU__USE__S_AXI_GP2              1   \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH         128 \
    CONFIG.PSU__USE__IRQ0                   1   \
    CONFIG.PSU__FPGA_PL0_ENABLE             1   \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ 250 \
    CONFIG.PSU__NUM_FABRIC_RESETS           1   \
] $ps

create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 proc_sys_reset_0
set sc_ctrl [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_ctrl]
set_property -dict [list CONFIG.NUM_SI 1 CONFIG.NUM_MI 1] $sc_ctrl
set sc_data [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_data]
set_property -dict [list CONFIG.NUM_SI 2 CONFIG.NUM_MI 1] $sc_data

# In0 / In1 reserved (old DMA), In2 = accelerator -> pl_ps_irq0[2] -> GIC ID 123
set irq_cat [create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilconcat:1.0 irq_concat]
set_property -dict [list CONFIG.NUM_PORTS 3] $irq_cat
set irq_zero [create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilconstant:1.0 irq_zero]
set_property -dict [list CONFIG.CONST_WIDTH 1 CONFIG.CONST_VAL 0] $irq_zero

# =====================================================================
# seg_accel hierarchy
# =====================================================================
set H /seg_accel
create_bd_cell -type hier seg_accel
create_bd_pin -dir I -type clk $H/aclk
create_bd_pin -dir I -type rst $H/aresetn
create_bd_pin -dir O -type intr $H/irq
create_bd_intf_pin -mode Slave  -vlnv xilinx.com:interface:aximm_rtl:1.0 $H/s_axi_ctrl
create_bd_intf_pin -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 $H/m_axi_rd
create_bd_intf_pin -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 $H/m_axi_wr

current_bd_instance $H
mref axi_regfile    seg_accel_regfile
mref desc_rom       seg_accel_desc_rom
mref data_mover     seg_accel_data_mover
mref router_a       seg_accel_router_a
mref router_b       seg_accel_router_b
mref compute_engine seg_accel_engine

create_bd_cell -type hier control_unit
current_bd_instance $H/control_unit
mref layer_seq  seg_accel_seq
mref loop_gen   seg_accel_loopgen
mref page_table seg_accel_page_table

current_bd_instance $H
create_bd_cell -type hier onchip_buffers
current_bd_instance $H/onchip_buffers
mref act_buf seg_accel_tdpram {CONFIG.AW 14 CONFIG.PRIM block}
mref wgt_buf seg_accel_tdpram {CONFIG.AW 16 CONFIG.PRIM ultra}
mref out_buf seg_accel_tdpram {CONFIG.AW 13 CONFIG.PRIM block}
current_bd_instance /

set CU $H/control_unit
set BF $H/onchip_buffers

# ---- hierarchy boundary ----
inet $H/s_axi_ctrl        $H/axi_regfile/s_axi
inet $H/data_mover/m_axi_rd $H/m_axi_rd
inet $H/data_mover/m_axi_wr $H/m_axi_wr
net  $H/axi_regfile/irq   $H/irq
net  $H/aresetn           $H/axi_regfile/aresetn
net  $H/aclk $H/axi_regfile/aclk $H/desc_rom/clk $H/data_mover/clk $H/compute_engine/clk \
     $CU/layer_seq/clk $CU/loop_gen/clk $CU/page_table/clk

# ---- core reset (aresetn | CTRL.soft_reset) ----
net $H/axi_regfile/core_rst $H/data_mover/rst $H/compute_engine/rst \
    $CU/layer_seq/rst $CU/loop_gen/rst $CU/page_table/rst

# ---- register file <-> layer sequencer / loop generator ----
net $H/axi_regfile/start_pulse $CU/layer_seq/start
net $H/axi_regfile/prog_sel    $CU/layer_seq/prog_sel
net $H/axi_regfile/stop_at     $CU/layer_seq/stop_at
foreach {seq rf} {busy st_busy done st_done error st_error stopped st_stopped
                  done_pulse done_pulse cur_layer cur_layer cycles cycles err_info err_info} {
    net $CU/layer_seq/$seq $H/axi_regfile/$rf
}
foreach p {frame_addr out_addr weight_base} { net $H/axi_regfile/$p $CU/loop_gen/$p }

# ---- descriptor ROM ----
net $CU/layer_seq/rom_en   $H/desc_rom/en
net $CU/layer_seq/rom_addr $H/desc_rom/addr
net $H/desc_rom/dout       $CU/layer_seq/rom_dout

# ---- sequencer <-> loop generator ----
net $CU/layer_seq/desc     $CU/loop_gen/desc
net $CU/layer_seq/lg_start $CU/loop_gen/start
foreach {lg seq} {done lg_done err lg_err err_code lg_err_code err_src lg_err_src} {
    net $CU/loop_gen/$lg $CU/layer_seq/$seq
}

# ---- loop generator <-> page table ----
foreach {lg pt} {pt_set_valid set_valid pt_set_page set_page pt_set_state set_state
                 pt_set_tag set_tag pt_set_bank set_bank} {
    net $CU/loop_gen/$lg $CU/page_table/$pt
}
net $CU/page_table/pt_state $CU/loop_gen/pt_state

# ---- CU -> Data Mover (§7.1); done also updates the page table ----
foreach p {dm_valid dm_op dm_ddr_addr dm_page dm_buf_addr dm_src_page dm_rows
           dm_row_len dm_ddr_stride dm_buf_stride} {
    net $CU/loop_gen/$p $H/data_mover/$p
}
net $H/data_mover/dm_ready     $CU/loop_gen/dm_ready
net $H/data_mover/dm_err       $CU/loop_gen/dm_err
net $H/data_mover/dm_done      $CU/loop_gen/dm_done      $CU/page_table/dm_done
net $H/data_mover/dm_done_page $CU/loop_gen/dm_done_page $CU/page_table/dm_done_page

# ---- CU -> Data Routers (§7.2) ----
foreach p {sel_a page_base_a} { net $CU/loop_gen/$p $H/router_a/$p }
foreach p {sel_b_in sel_b_out page_base_b_in page_base_b_out} { net $CU/loop_gen/$p $H/router_b/$p }

# ---- CU -> Compute Engine (§7.3) ----
foreach p {eng_start eng_op eng_arg eng_in_page eng_w_base eng_out_page eng_len} {
    net $CU/loop_gen/$p $H/compute_engine/$p
}
foreach p {eng_busy eng_done eng_err} { net $H/compute_engine/$p $CU/loop_gen/$p }

# ---- buffer ports (BRAM interfaces) ----
# onchip_buffers gets named pins: <bank>_a (Router A side), <bank>_b (Router B side)
inet $H/data_mover/buf_port    $H/router_a/mover_port
foreach bank {act wgt out} {
    foreach side {a b} {
        create_bd_intf_pin -mode Slave -vlnv xilinx.com:interface:bram_rtl:1.0 $BF/${bank}_$side
        inet $BF/${bank}_$side $BF/${bank}_buf/port_$side
        inet $H/router_$side/${bank}_port $BF/${bank}_$side
    }
}
inet $H/compute_engine/in_port  $H/router_b/eng_in_port
inet $H/compute_engine/w_port   $H/router_b/eng_w_port
inet $H/compute_engine/out_port $H/router_b/eng_out_port

# =====================================================================
# Top-level wiring
# =====================================================================
net zynq_ultra_ps_e_0/pl_clk0 zynq_ultra_ps_e_0/maxihpm0_fpd_aclk zynq_ultra_ps_e_0/saxihp0_fpd_aclk \
    proc_sys_reset_0/slowest_sync_clk smartconnect_ctrl/aclk smartconnect_data/aclk $H/aclk
net zynq_ultra_ps_e_0/pl_resetn0 proc_sys_reset_0/ext_reset_in
net proc_sys_reset_0/peripheral_aresetn smartconnect_ctrl/aresetn smartconnect_data/aresetn $H/aresetn

inet zynq_ultra_ps_e_0/M_AXI_HPM0_FPD smartconnect_ctrl/S00_AXI
inet smartconnect_ctrl/M00_AXI        $H/s_axi_ctrl
inet $H/m_axi_rd                      smartconnect_data/S00_AXI
inet $H/m_axi_wr                      smartconnect_data/S01_AXI
inet smartconnect_data/M00_AXI        zynq_ultra_ps_e_0/S_AXI_HP0_FPD

net irq_zero/dout   irq_concat/In0 irq_concat/In1
net $H/irq          irq_concat/In2
net irq_concat/dout zynq_ultra_ps_e_0/pl_ps_irq0

# ---------------- address map ----------------
assign_bd_address
set ctrl_seg [get_bd_addr_segs -of [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] -filter {NAME =~ *axi_regfile*}]
set_property offset 0xA0000000 $ctrl_seg
set_property range  64K        $ctrl_seg

regenerate_bd_layout
regenerate_bd_layout -hierarchy [get_bd_cells $CU]
regenerate_bd_layout -hierarchy [get_bd_cells $BF]

# seg_accel: columns as in accel_shell_arch.svg
#   regfile / ROM | control unit | data mover / engine | router A / B | buffers
foreach {cell loc} {
    axi_regfile    {1  200 150}   desc_rom       {1  200 800}
    control_unit   {2  750 450}
    data_mover     {3 1350 150}   compute_engine {3 1350 850}
    router_a       {4 1900 150}   router_b       {4 1900 850}
    onchip_buffers {5 2400 500}
} {
    set_property LOCATION $loc [get_bd_cells $H/$cell]
}
validate_bd_design
save_bd_design

# ---------------- HDL wrapper as synthesis top ----------------
set bd_file [get_files $bd_name.bd]
set wrapper [make_wrapper -files $bd_file -top]
if {[get_files -quiet $wrapper] eq ""} { add_files -norecurse $wrapper }
set_property top ${bd_name}_wrapper [get_filesets sources_1]
update_compile_order -fileset sources_1

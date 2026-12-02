# Phase 3 block design changes (run once, Vivado closed):
#   vivado -mode batch -nojournal -log build/bd_phase3.log -source scripts/bd_phase3.tcl
#
#  1. re-package seg_accel_regs as v3 (inputs perf_eng0_busy, perf_eng1_busy, perf_dm_busy)
#  2. act_buf / wgt_buf / out_buf (Block Memory Generator, BRAM) -> page_mem: 16 x 32 KB
#     URAM banks (xpm_memory); the three AXI BRAM Controllers stay, act window 256 KB,
#     out 128 KB, wgt 128 KB
#  3. router_b -> crossbar (2 engines x in / w / out -> 16 pages); engine_1 + loop_gen_1
#     (lane 1); page_table second set port; dm_cmd second command port + drain
#     (reset by peripheral_reset only, abort / soft_reset drain it)
#  4. layer_seq dispatch to two lanes, lg_abort to lanes, engines, page_table, dm_cmd
# The block design and component.xml are backed up to build/ first.
set root [file normalize [file dirname [info script]]/..]
set xml  $root/ip_repo/seg_accel_regs_1_0/component.xml
set bdir $root/segformer_major_project.srcs/sources_1/bd/design_1
file mkdir $root/build/phase3_backup
file delete -force $root/build/phase3_backup/design_1
file copy -force $bdir $root/build/phase3_backup/design_1
file copy -force $xml  $root/build/phase3_backup/component.xml

# --- 1. re-package the register IP --------------------------------------------
create_project -in_memory -part xck26-sfvc784-2LV-c
ipx::edit_ip_in_project -upgrade true -name regs_edit -directory $root/build/regs_edit $xml
set core [ipx::current_core]
ipx::merge_project_changes files $core
ipx::merge_project_changes hdl_parameters $core
ipx::merge_project_changes ports $core
set_property value 8 [ipx::get_user_parameters C_S00_AXI_ADDR_WIDTH -of_objects $core]
set_property value 8 [ipx::get_hdl_parameters  C_S00_AXI_ADDR_WIDTH -of_objects $core]
foreach bi [ipx::get_bus_interfaces -of_objects $core] {
    set pm [ipx::get_port_maps -of_objects $bi]
    if {[llength $pm] == 1 && [get_property physical_name $pm] in {soft_reset perf_eng0_busy perf_eng1_busy perf_dm_busy}} {
        puts "PHASE3: removing inferred interface [get_property name $bi] on [get_property physical_name $pm]"
        ipx::remove_bus_interface [get_property name $bi] $core
    }
}
set_property core_revision [expr {[get_property core_revision $core] + 1}] $core
ipx::update_checksums $core
ipx::check_integrity $core
ipx::save_core $core
puts "PHASE3: seg_accel_regs re-packaged, revision [get_property core_revision $core],\
      ports: [lsort [get_property name [ipx::get_ports -of_objects $core]]]"
close_project
catch {close_project}

# --- 2..4. block design -----------------------------------------------------------
open_project $root/segformer_major_project.xpr
update_ip_catalog -rebuild
if {[get_files -quiet $root/rtl/seg_accel_page_mem.v] eq ""} {
    add_files -norecurse $root/rtl/seg_accel_page_mem.v
}
update_compile_order -fileset sources_1
open_bd_design [get_files design_1.bd]

upgrade_ip [get_bd_cells seg_accel_regs_0]
update_module_reference [get_ips {design_1_layer_seq_0 design_1_loop_gen_0 design_1_page_table_0 \
                                  design_1_dm_cmd_0 design_1_router_b_0 design_1_engine_0}]

# BMG buffers out, page_mem, lane 1 in
delete_bd_objs [get_bd_cells {act_buf wgt_buf out_buf}]
create_bd_cell -type module -reference seg_accel_page_mem page_mem
create_bd_cell -type module -reference seg_accel_engine   engine_1
create_bd_cell -type module -reference seg_accel_loopgen  loop_gen_1

# the AXI BRAM Controller checks READ_WRITE_MODE on the memory side of BRAM_PORTA
# (Block Memory Generator sets it; a module reference has to be told)
foreach p {s_act s_out s_wgt} {
    set ip [get_bd_intf_pins page_mem/$p]
    set_property CONFIG.READ_WRITE_MODE READ_WRITE $ip
    puts "PHASE3: page_mem/$p MASTER_TYPE [get_property CONFIG.MASTER_TYPE $ip] MEM_SIZE [get_property CONFIG.MEM_SIZE $ip]\
          READ_WRITE_MODE [get_property CONFIG.READ_WRITE_MODE $ip] READ_LATENCY [get_property CONFIG.READ_LATENCY $ip]"
}

# connect src -> dst; dst leaves the net it was on (if any), dst joins src's net
proc jn {src dst} {
    set d [get_bd_pins $dst]
    set n [get_bd_nets -quiet -of_objects $d]
    if {$n ne ""} { disconnect_bd_net $n $d }
    connect_bd_net [get_bd_pins $src] $d
}
proc ji {a b} {
    foreach p [list $a $b] {
        set n [get_bd_intf_nets -quiet -of_objects [get_bd_intf_pins $p]]
        if {$n ne ""} { delete_bd_objs $n }
    }
    connect_bd_intf_net [get_bd_intf_pins $a] [get_bd_intf_pins $b]
}

set clk zynq_ultra_ps_e_0/pl_clk0
foreach c {page_mem router_b engine_1 loop_gen_1} { jn $clk $c/clk }
foreach c {engine_1 loop_gen_1} { jn cu_rst_or/Res $c/rst }
jn proc_sys_reset_0/peripheral_reset dm_cmd/rst

# AXI side of the pages
ji act_bram_ctrl/BRAM_PORTA page_mem/s_act
ji wgt_bram_ctrl/BRAM_PORTA page_mem/s_wgt
ji out_bram_ctrl/BRAM_PORTA page_mem/s_out

# engines <-> crossbar <-> page banks
foreach e {0 1} c {engine engine_1} {
    ji $c/in_port  router_b/e${e}_in_port
    ji $c/w_port   router_b/e${e}_w_port
    ji $c/out_port router_b/e${e}_out_port
}
foreach s {pb_en pb_we pb_addr pb_din} { jn router_b/$s page_mem/$s }
jn page_mem/pb_dout router_b/pb_dout

# loop_gen <-> engine (both lanes)
foreach lg {loop_gen loop_gen_1} en {engine engine_1} {
    foreach s {eng_start eng_op eng_arg eng_in_page eng_in2_page eng_out_page eng_len} { jn $lg/$s $en/$s }
    foreach s {eng_busy eng_done eng_err} { jn $en/$s $lg/$s }
    jn layer_seq/lg_abort $en/abort
    jn layer_seq/lg_abort $lg/abort
    jn layer_seq/desc $lg/desc
    jn dm_cmd/dm_err $lg/dm_err
    jn page_table/pt_state $lg/pt_state
    foreach s {frame_addr out_addr weight_base wdt_limit} { jn seg_accel_regs_0/$s $lg/$s }
}

# lane 1 -> layer_seq, dm_cmd port 1, page_table set port 1
jn layer_seq/lg1_start loop_gen_1/start
foreach s {done err err_code err_src} { jn loop_gen_1/$s layer_seq/lg1_$s }
foreach s {dm_valid dm_op dm_ddr_addr dm_page dm_buf_addr dm_src_page dm_rows dm_row_len dm_ddr_stride dm_buf_stride} {
    jn loop_gen_1/$s dm_cmd/[string map {dm_ dm1_} $s]
}
jn dm_cmd/dm1_ready loop_gen_1/dm_ready
jn loop_gen_1/pt_set_valid page_table/set1_valid
jn loop_gen_1/pt_set_page  page_table/set1_page
jn loop_gen_1/pt_set_state page_table/set1_state

# abort / drain / perf counters
jn layer_seq/lg_abort page_table/clear
jn layer_seq/lg_abort dm_cmd/abort
jn seg_accel_regs_0/soft_reset dm_cmd/soft_reset
jn dm_cmd/dm_busy layer_seq/dm_busy
jn dm_cmd/dm_busy seg_accel_regs_0/perf_dm_busy
jn engine/eng_busy   seg_accel_regs_0/perf_eng0_busy
jn engine_1/eng_busy seg_accel_regs_0/perf_eng1_busy

# descriptor RAM power-on contents (rtl/mem/desc_rom.coe regenerated for phase 3)
set_property CONFIG.Coe_File [file normalize $root/rtl/mem/desc_rom.coe] [get_bd_cells desc_rom]

# address windows: act 256 KB (pages 0-7), out 128 KB (8-11), wgt 128 KB (12-15)
foreach sp {axi_datamover_0/Data_MM2S axi_datamover_0/Data_S2MM zynq_ultra_ps_e_0/Data} {
    set pre [string map {/ _} [lindex [split $sp /] 0]]
    foreach {ctrl range} {act 256K out 128K wgt 128K} {
        set seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces $sp] -filter "NAME =~ *${ctrl}_bram_ctrl_Mem0"]
        set_property range $range $seg
        puts "PHASE3: $seg offset [get_property offset $seg] range [get_property range $seg]"
    }
}

# nothing left dangling from the old ports
foreach n [get_bd_nets] {
    if {[llength [get_bd_pins -quiet -of_objects $n]] + [llength [get_bd_ports -quiet -of_objects $n]] < 2} {
        puts "PHASE3: deleting dangling net $n"
        delete_bd_objs $n
    }
}
foreach n [get_bd_intf_nets] {
    if {[llength [get_bd_intf_pins -quiet -of_objects $n]] + [llength [get_bd_intf_ports -quiet -of_objects $n]] < 2} {
        puts "PHASE3: deleting dangling interface net $n"
        delete_bd_objs $n
    }
}

validate_bd_design
foreach c {layer_seq loop_gen loop_gen_1 engine engine_1 router_b page_mem page_table dm_cmd} {
    foreach p [get_bd_pins -of_objects [get_bd_cells $c]] {
        if {[get_property DIR $p] eq "I" && [get_bd_nets -quiet -of_objects $p] eq "" &&
            [catch {get_bd_intf_pins -quiet -of_objects $p} ip] == 0 && $ip eq ""} {
            puts "PHASE3: unconnected input $p"
        }
    }
}
save_bd_design
close_project
puts "PHASE3: DONE"

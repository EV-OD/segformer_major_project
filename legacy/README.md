# Legacy: the first outer-shell prototype (early phase 1)

Files from the first version of the accelerator shell, kept for the record. They
are **not** used by the build (`scripts/build_lowmem.tcl`) or by the testbenches
(`sim/run_all.sh`):

| File | Replaced by |
|---|---|
| `rtl/seg_accel_data_mover.v` (hand-written AXI DMA: LOAD / STORE / COPY) | AXI DataMover IP + `rtl/seg_accel_dm_cmd.v` |
| `rtl/seg_accel_regfile.v` (AXI4-Lite register file) | packaged IP `ip_repo/seg_accel_regs_1_0` |
| `rtl/seg_accel_router_a.v`, `rtl/seg_accel_tdpram.v` | `rtl/seg_accel_page_mem.v` (URAM page banks), `rtl/seg_accel_router_b.v` |
| `rtl/seg_accel_desc_rom.v` | descriptor RAM in the block design (`rtl/mem/desc_rom.*`) |
| `scripts/build_bd.tcl` (rebuilt the BD from scratch) | `scripts/design_1_bd.tcl` and the per-phase `scripts/bd_phase*.tcl` |
| `sim/seg_accel_shell.v`, `sim/seg_accel_cu.v`, `sim/axi_mem_model.v`, `sim/tb_seg_accel_shell.v` | `sim/accel_sys.v` and the current testbenches |

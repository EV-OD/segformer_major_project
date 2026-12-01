set(IOMODULE_NUM_DRIVER_INSTANCES "")
set(UARTLITE_NUM_DRIVER_INSTANCES "")
set(UARTNS550_NUM_DRIVER_INSTANCES "")
set(UARTPS_NUM_DRIVER_INSTANCES "psu_uart_1")
set(UARTPS0_PROP_LIST "0xff010000")
list(APPEND TOTAL_UARTPS_PROP_LIST UARTPS0_PROP_LIST)
set(UARTPSV_NUM_DRIVER_INSTANCES "")
set(psu_ddr_1_memory_1 "0x800000000;0x80000000")
set(psu_ddr_0_memory_0 "0x0;0x7ff00000")
set(psu_ocm_ram_0_memory_0 "0xfffc0000;0x40000")
set(act_bram_ctrl_memory_0 "0xa1000000;0x20000")
set(wgt_bram_ctrl_memory_2 "0xa1200000;0x20000")
set(out_bram_ctrl_memory_1 "0xa1400000;0x10000")
set(DDR psu_ddr_0_memory_0)
set(CODE psu_ddr_0_memory_0)
set(DATA psu_ddr_0_memory_0)
set(TOTAL_MEM_CONTROLLERS "psu_ddr_1_memory_1;psu_ddr_0_memory_0;psu_ocm_ram_0_memory_0;act_bram_ctrl_memory_0;wgt_bram_ctrl_memory_2;out_bram_ctrl_memory_1")
set(MEMORY_SECTION "MEMORY
{
	psu_ddr_1_memory_1 : ORIGIN = 0x800000000, LENGTH = 0x80000000
	psu_ddr_0_memory_0 : ORIGIN = 0x0, LENGTH = 0x7ff00000
	psu_qspi_linear_0_memory_0 : ORIGIN = 0xc0000000, LENGTH = 0x20000000
	psu_ocm_ram_0_memory_0 : ORIGIN = 0xfffc0000, LENGTH = 0x40000
	act_bram_ctrl_memory_0 : ORIGIN = 0xa1000000, LENGTH = 0x20000
	wgt_bram_ctrl_memory_2 : ORIGIN = 0xa1200000, LENGTH = 0x20000
	out_bram_ctrl_memory_1 : ORIGIN = 0xa1400000, LENGTH = 0x10000
}")
set(STACK_SIZE 0x2000)
set(HEAP_SIZE 0x2000)

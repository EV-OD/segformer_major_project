# Regenerate the Vitis platform (FSBL, psu_init, BSP) from design_1_wrapper.xsa.
# Needed whenever the block design changes PS settings, e.g. the PL clock: the
# FSBL's psu_init programs pl_clk0 (CRL_APB PL0_REF_CTRL). Usage (from the
# project root):
#   /tools/Xilinx/2025.2/Vitis/bin/vitis -s scripts/update_platform.py
import os
import shutil
import vitis

root = os.getcwd()
plat = os.path.join(root, "segformer_platform")
client = vitis.create_client()
client.set_workspace(path=root)
platform = client.get_component(name="segformer_platform")
platform.update_hw(hw_design=os.path.join(root, "design_1_wrapper.xsa"))
# update_hw refreshes hw/sdt but not the FSBL's own copy of psu_init, which is
# what the FSBL is compiled from
for f in ("psu_init.c", "psu_init.h"):
    shutil.copy(os.path.join(plat, "hw", "sdt", f), os.path.join(plat, "zynqmp_fsbl", f))
platform.build()
vitis.dispose()

# items -- every lane records its Work item and where the hardware put it.
#   a0 = out base. N = ITEM_COUNT; field f of item i at out[f*N + i]:
#   f0 ITEM_IDX, f1 ITEM_COUNT, f2 blockIdx, f3 blockDim, f4 threadIdx
# Indexed by ITEM_IDX only, so it runs unchanged under LAUNCH (items =
# global ids) and LAUNCH.R. Straight-line on purpose (no branches):
# run_grid_tests.py uses (kernel_end - kernel)/4 as the per-warp issue count.
    .include "simt_macros.inc"
    .text
    .globl kernel
    .globl kernel_end
kernel:
    SIMT_ITEM_IDX   t0
    SIMT_ITEM_COUNT t1
    SIMT_BLOCK_IDX  t2
    SIMT_BLOCK_DIM  t3
    SIMT_THREAD_IDX t4
    slli t5, t0, 2
    add  a1, a0, t5          # a1 = &out[item] (field 0)
    slli t6, t1, 2           # bytes per field
    sw   t0, 0(a1)
    add  a1, a1, t6
    sw   t1, 0(a1)
    add  a1, a1, t6
    sw   t2, 0(a1)
    add  a1, a1, t6
    sw   t3, 0(a1)
    add  a1, a1, t6
    sw   t4, 0(a1)
    ret
kernel_end:

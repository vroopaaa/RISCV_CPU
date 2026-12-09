# uneven -- blocks that cost different, exactly known amounts, to test how
# blocks are handed to SMs. a0 = &iters[0]; every warp of block b spins
# iters[b] times (iters[b] >= 1) in a warp-uniform loop, then returns.
# Issue count per warp, used by run_grid_tests.py:
#   (loop - kernel)/4 + 2*iters[b] + (kernel_end - loop_end)/4
    .include "simt_macros.inc"
    .text
    .globl kernel
    .globl loop
    .globl loop_end
    .globl kernel_end
kernel:
    SIMT_BLOCK_IDX t0
    slli t0, t0, 2
    add  t0, a0, t0
    lw   t1, 0(t0)           # t1 = iters[block]
loop:
    addi t1, t1, -1
    bnez t1, loop            # same count on every lane: warp-uniform
loop_end:
    ret
kernel_end:

# launch_work -- a Work launch's device cycles are part of the host's count.
# LAUNCH.R runs identity.s's straight-line kernel over N = 64 items. On the
# default GPU (4 SMs x 128 threads) the Workforce splits them into 2 blocks of
# 32 (64/4 = 16, rounded up to a warp), on SM 0 and SM 1 in parallel, so the
# device cycles are ONE warp's instructions -- against launch.s's one block of
# 64 threads = 2 warps on one SM. a0 = device cycles + 2 (the first read's own
# cycle and the LAUNCH.R's cycle).
    .include "simt_macros.inc"
    .text
    .globl _start
    .globl _end
_start:
    li   a0, 0x100000              # kernel arg: output base
    la   t0, kernel
    li   t1, 64                    # N items
    rdcycle s0
    SIMT_RUN t0, t1
    rdcycle s1
    sub  a0, s1, s0
_end:
    j    _end

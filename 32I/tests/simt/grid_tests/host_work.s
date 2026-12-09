# host_work -- the host CPU runs `kernel` (link with items.s) as Work over
# N items (set with --defsym) with LAUNCH.R, then writes a marker to prove it
# resumed after the launch. The program never says threads, blocks or SMs.
    .include "simt_macros.inc"
    .ifndef MARKER_ADDR            # --defsym MARKER_ADDR=... moves it past a big output
    .equ MARKER_ADDR, 0x180000
    .endif
    .text
    .globl _start
    .globl _end
_start:
    la   sp, _stack_top
    li   a0, 0x100000              # kernel arg: output base
    la   t0, kernel
    li   t1, N
    SIMT_RUN t0, t1
    li   t2, 0x600D
    li   t3, MARKER_ADDR
    sw   t2, 0(t3)                 # "host ran after the launch"
_end:
    j    _end

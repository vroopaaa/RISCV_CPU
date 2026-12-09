# host_work_two -- link with items.s. Three Work launches in a row: N1 items
# into OUT1, then N = 0 (must do nothing), then N2 items into OUT2. Checks that
# each launch starts from fresh state and the last one is what is reported.
    .include "simt_macros.inc"
    .equ MARKER_ADDR, 0x180000
    .text
    .globl _start
    .globl _end
_start:
    la   sp, _stack_top
    la   t0, kernel
    li   a0, OUT1
    li   t1, N1
    SIMT_RUN t0, t1
    li   a0, OUT2
    li   t1, 0                     # empty Work: nothing runs
    SIMT_RUN t0, t1
    li   t1, N2
    SIMT_RUN t0, t1
    li   t2, 0x600D
    li   t3, MARKER_ADDR
    sw   t2, 0(t3)
_end:
    j    _end

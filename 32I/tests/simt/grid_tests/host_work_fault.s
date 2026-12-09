# host_work_fault -- like host_fault.s, but the kernel (bad_instr.s or
# runaway.s) runs as Work over N items with LAUNCH.R. The CPU must halt right
# after the launch: the marker is never written.
    .include "simt_macros.inc"
    .equ MARKER_ADDR, 0x180000
    .text
    .globl _start
    .globl launch_at
_start:
    la   sp, _stack_top
    li   a0, 0x100000
    la   t0, kernel
    li   t1, N
    li   t2, 0x600D
    li   t3, MARKER_ADDR
launch_at:
    SIMT_RUN t0, t1
    sw   t2, 0(t3)           # must never run
_end:
    j    _end

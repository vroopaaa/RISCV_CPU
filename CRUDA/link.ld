/* SparseViT programs: 64 MB RAM, matching 32I/tests/basic/main.cpp's Memory.
   The top of RAM belongs to the stacks (docs/design/00-overview.md section 6):
   GPU lane stacks 0x3F70000-0x3FEFFFF, host stack 0x3FF0000-0x3FFFFFF. */
MEMORY
{
  RAM (rwx) : ORIGIN = 0x00000000, LENGTH = 64M
}

SECTIONS
{
  .text   : { *(.text*) } > RAM
  .rodata : { *(.rodata*) *(.srodata*) } > RAM
  .data   : { *(.data*) *(.sdata*) } > RAM
  .bss    : { *(.sbss*) *(.bss*) *(COMMON) } > RAM
  _program_end = .;

  /* The RISC-V ABI keeps sp 16-byte aligned: va_arg finds a 64-bit variadic
     argument (e.g. nn_printf's %llu) by aligning a stack address to 8, so an
     sp that is only 4-byte aligned reads it one register off. */
  _stack_top = ORIGIN(RAM) + LENGTH(RAM) - 16;

  ASSERT(_stack_top % 16 == 0, "the stack top must be 16-byte aligned (RISC-V ABI)")

  ASSERT(_program_end <= 0x3F70000, "program overlaps the GPU lane stacks (ends above 0x3F70000)")
}

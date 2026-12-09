# Console output: `nn_print` / `nn_printf` (32I hardware change)

Programs on RSVP had no way to print. They are built `-nostdlib`, so there is no C
library `printf`. A C library would not help either: its `write` ends in an `ECALL`,
which the emulator rejects (it prints an error and skips the instruction). The only
prints were debug dumps of memory and NPU tiles.

The 12-step ViT block runs for billions of emulated cycles, so a program needs to say
which step it has reached while it runs.

## 1. The device

`Memory::CONSOLE_ADDR = 0x90000000` is a one-address console. It is outside RAM and the
NPU window (`0x80000000`).

- A **store** of any width there prints its low byte on the emulator's stdout. A `'\n'`
  flushes it, so a terminal or a pipe sees each line as soon as it is printed.
- A **load** from it returns 0.
- Stores reach memory only from committed instructions. On the superscalar host, a slot
  squashed by a mispredict never stores, so nothing is printed speculatively.

`run_test` (32I/tests/basic/main.cpp) prints `--- Program Output ---` just before the
first instruction runs. Whatever the program prints comes between that line and
`--- Final State ---`.

## 2. The C side

In `nn.h`:

- `NN_CONSOLE_ADDR`;
- `nn_putc(c)`, one inline store;
- `nn_print(s)` and `nn_printf(fmt, ...)`, both in `kernels/print.c`.

`nn_printf` handles this subset of printf:

| Part | Supported |
|---|---|
| conversions | `%d %i %u %x %X %c %s %%` |
| flags | `-` (left-align), `0` (zero-pad after the sign) |
| width | yes |
| length | `l` (32-bit here), `ll` (64-bit, e.g. `%llu` for a cycle count) |
| precision, floats | no |

Anything else is printed as written, so a wrong format shows up in the output. The
declaration carries `format(printf, 1, 2)`, so gcc checks the arguments.

There is no libgcc either. 64-bit numbers are converted to decimal by long division 16
bits at a time, so every step is a 32-bit divide. There is no `__udivdi3`.

**Rules:**

- **Host code only.** SM lanes can store to the console too, but 32 lanes' characters
  would interleave.
- **Keep prints out of timed regions.** A print costs host cycles, roughly 20–40 per
  character at -O2.
- **The stack must be 16-byte aligned** (RISC-V ABI). GCC's `va_arg` finds a 64-bit
  variadic argument by aligning a stack address to 8. `CRUDA/link.ld` used to set
  `_stack_top` to RAM top − 4, which made `%lld` read the register pair one register
  off. It is now RAM top − 16, with a link-time `ASSERT`.

## 3. Harnesses

- `run_nn_tests.py`:
  - `simulate()` returns the printed text as a fifth value.
  - `simulate(..., echo=f)` also calls `f(line)` for each line while the program runs.
  - A case with an `output` key has its printed text compared exactly.
- `models/sparse_vit_det/run_vit.py` saves each mode's text in
  `build/vit/<cruda|baseline>/output_<mode>.txt`. With `-v` it shows the scalar runs'
  text live, prefixed with the program's name.

## 4. Tests

`run_nn_tests.py --lego print` (`tests/t_print.c`) prints two kinds of lines:

- fixed edge cases: INT32/INT64 minimum and maximum, zero, every flag and width
  combination, `%s`, `%c` and `%%`;
- 40 rows of random 32- and 64-bit values of every magnitude.

The expected text is the same format strings applied with Python's `%` operator. It
runs scalar and superscalar at widths 1/2/4/10. Two mutations were caught: zero padding
placed before the sign, and `div10` dropping the top 16 bits.

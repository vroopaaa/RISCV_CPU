# Work launch -- the hardware splits the work, not the program

**Status: design, not implemented.** Builds on `grid_launch_plan.md` (the
current LAUNCH, implemented) and the rules in `plan.md` ("Grid launch").

## 1. Goal and non-goals

**Goal (PyTorch-like launch).** A program says *what* to do and *how much*:
"run `kernel` for items 0..N-1". It never chooses threads per block, blocks or
SMs. N can be any number. The same program binary runs unchanged, with the
same results, on a GPU with a different number of SMs or warps; only the cycle
count changes.

**Non-goals** (deferred):
- Several blocks resident on one SM at once. An SM still holds one block.
- BAR / WSPAWN / shared memory. Items must be independent of each other.
- Removing the current LAUNCH (funct3 0). It stays for the existing tests.

**Standard terms** (for reports): Work ≈ SYCL `parallel_for(range(N))` /
OpenCL global work size with non-uniform work-groups (OpenCL 2.0); a block ≈
CUDA thread block / CTA; GridLauncher dispatch ≈ the GPU's block scheduler.

## 2. Terms and variables

| name | meaning | set by |
|---|---|---|
| **Work** | {kernel entry, N, args}: do item i for i = 0..N-1 | the program |
| **N** | number of items; one lane per item | the program (rs2) |
| **nsm** | `NUM_SMS`, number of SMs | build config |
| **tpsm** | `SIMTCore::MAX_THREADS_PER_BLOCK` = `WARPS_RESIDENT` × 32, the threads one SM holds | build config |
| **B** | threads per block | Workforce |
| **nb** | number of blocks | Workforce |
| **block k** | {first item, count} | Workforce |
| **Workforce** | splits N into blocks from the hardware config; plans only | GPU |
| **GridLauncher** | gives each block to the next free SM; adds the cycles | GPU |

## 3. Data flow

**Build time** (fixed per emulator binary, never visible to the program):
`NUM_SMS`, `WARPS_RESIDENT`, `THREADS_PER_WARP` = 32, `STACK_BYTES_PER_THREAD`
= 1KB, `CPU::HOST_STACK_RESERVE` = 64KB.

**Construction** (once): `GridLauncher gpu(&memory, CPU::HOST_STACK_RESERVE)`
computes `device_stack_top = mem->size() - host_stack_reserve`, checks the RAM
holds the reserve plus nsm × tpsm × 1KB of device stacks, and creates nsm
`SIMTCore`s. Unchanged.

**Each LAUNCH.R:**

```
program:  rs1 = entry (kernel address, put there by compiler + linker)
          rs2 = N
          a0  = args
   │
CPU::run_launch(funct3 = 1)  ──►  gpu->launch_workforce(entry, N, args)
                                     │
   Workforce(N, nsm, tpsm) → B, nb, block k = {first_k, count_k}
                                     │
   for k = 0 .. nb-1:
       sm = the SM with the fewest cycles so far (tie → lowest sm)
       BlockLaunch { entry, args, block_id = k, block_dim = count_k,
                     grid_dim = nb, item_base = first_k, item_count = N,
                     stack_top = device_stack_top }
       issued = SIMTCore[sm].run_block(...)
       cycles_per_sm[sm] += issued;  block_sm[k] = sm
       fault / timeout → abandon the remaining blocks
                                     │
   return max(cycles_per_sm)  ──►  CPU: cycle_count += device cycles;
                                        halt on fault / timeout; else pc + 4
```

Each live lane starts with pc = entry, a0 = args, sp = its own 1KB stack,
ra = the block-return sentinel (as today).

## 4. ISA

### 4.1 LAUNCH.R -- custom-2 `0x5B`, funct3 1

```
.insn r 0x5B, 1, 0, x0, rs1, rs2        rs1 = entry, rs2 = N, a0 = args
```

- The host stalls until all N items are done, then adds the device cycles.
  The CPU halts if the GPU faulted or timed out (same as funct3 0).
- **N = 0** runs nothing: no error, 0 device cycles.
- N uses all 32 bits; there is no block-count limit.
- On the superscalar host it issues alone, like every `0x5B` (hazard_scan
  already keys on the opcode, not funct3).
- funct3 0 is unchanged. funct3 2-7 stay reserved (error, ignored).

### 4.2 New IDENT selectors -- custom-1 `0x2B` funct3 7, selector in funct7

| selector | name | value |
|---|---|---|
| 4 | `IDENT_ITEM_IDX` | `item_base + thread_idx`, this lane's item |
| 5 | `IDENT_ITEM_COUNT` | `item_count` (N) |

Selectors 0-3 (BLOCK_IDX, BLOCK_DIM, GRID_DIM, HW_TID) are unchanged and still
return their real values under LAUNCH.R. They depend on the hardware config,
so a Work kernel whose *results* depend on them is not portable (section 7).
`unsupported_name()` accepts selectors 0-5; 6 and up still fault.

Under the **old** LAUNCH, `item_base = block_id × block_dim` and
`item_count = grid_dim × block_dim`, so `simt_item_idx()` equals
`simt_global_id()` there and a kernel can use either launch.

## 5. Workforce -- splitting N into blocks

```
B  = min(tpsm, roundup32(ceil(N / nsm)))
nb = ceil(N / B)
block k:  first_k = k × B,   count_k = B          (k < nb-1)
          first_k = (nb-1) × B, count_k = N - first_k   (last block)
```

- Big N: full blocks of tpsm, so each SM is filled.
- Small N: blocks just big enough that every SM gets one (rounded up to whole
  warps, since a warp of 13 lanes costs the same as a warp of 32). This is what
  the row-wise legos do by hand today with 32-thread blocks.
- The last block's `block_dim = count_k`. `run_block` already masks the unused
  lanes of a partial last warp, so **no lane ever has an item ≥ N**, and
  kernels need no `if (i < N)` guard.
- Arithmetic is done in 64 bits (N near 2³² must not wrap).
- Blocks are computed on the fly from k (no block list is stored), the way a
  hardware block counter would do it.

Examples (nsm = 4, tpsm = 128):

| N | B | nb | blocks |
|---|---|---|---|
| 1 | 32 | 1 | {0,1} |
| 33 | 32 | 2 | {0,32} {32,1} |
| 256 | 64 | 4 | 4 × 64 |
| 1000 | 128 | 8 | 7 × 128, {896,104} |

Interface -- its own files, `32I/include/Workforce.h` and
`32I/src/Workforce.cpp`, so the splitting policy is one module the
GridLauncher calls and can be swapped without touching the dispatcher:

```cpp
struct WorkBlock { uint32_t first; uint32_t count; };
class Workforce {
  public:
    Workforce(uint32_t num_items, uint32_t num_sms, uint32_t threads_per_sm);
    uint32_t  block_size() const;     // B
    uint32_t  num_blocks() const;     // nb
    WorkBlock block(uint32_t k) const;
};
```

Workforce depends only on its three numbers (no `Memory`, no `SIMTCore`), so
it can be tested and reasoned about on its own. The new source joins every
build list that has `GridLauncher.cpp`: `32I/Makefile` (`SIMT_SRCS`,
`SIMT_DEPS`; `SRCS` is a wildcard), `scripts/emul` and
`scripts/assemblyinstruction`.

Later, not in this increment: a different policy per kernel (e.g. a kernel
that wants whole warps per row), or several kernels' Work in one launch. The
split above keeps those as Workforce changes only.

## 6. GridLauncher

- **`uint64_t launch_workforce(reg_t entry, uint32_t num_items, reg_t args)`**:
  builds a `Workforce`, dispatches its blocks as in section 3, returns the
  device cycles.
- **Next-free-SM dispatch for both launches.** `launch_grid` (funct3 0) uses
  the same rule instead of `b % NUM_SMS`. SMs run blocks to completion with no
  stalls, so "the SM with the fewest cycles so far" is the SM that becomes free
  first. When all blocks cost the same, this gives the same assignment as
  round-robin.
- Remembers which SM each block went to (`block_sm`), so `status_sm()` and the
  traces show the real assignment instead of assuming round-robin.
- New last-launch accessors for traces: whether it was a Work launch, N, B.
  `status_grid()` prints "N items in nb blocks of B" for a Work launch.
- `BlockLaunch` gains `item_base` and `item_count`.
- Fault and timeout handling, the per-block issue cap and the device stacks are
  unchanged.

## 7. Config independence

- `NUM_SMS` (GridLauncher.h) and `WARPS_RESIDENT` (SIMT.h) become build-time
  overridable through `-DGPU_NUM_SMS=` / `-DSIMT_WARPS_RESIDENT=` (`#ifndef`
  default, as `NPU_MAX_DIM` feeds `NPU::MAX_DIM`), with static_asserts
  that both are ≥ 1 and that `MAX_THREADS_PER_BLOCK` ≤ 256 (TID packs the
  thread index into 8 bits, so `WARPS_RESIDENT` ≤ 8). `MAX_THREADS_PER_BLOCK`,
  the register file and the device stack area already follow from them.
- **Claim:** a program that uses only LAUNCH.R gives bit-identical memory
  results on every config. It holds when:
  1. items are independent (no item reads what another item writes in the same
     launch; no BAR or shared memory, neither exists),
  2. divergence goes through SPLIT/JOIN (warp-uniform branches otherwise),
  3. results don't depend on `block_idx` / `block_dim` / `grid_dim` /
     `hw_tid` or on stack addresses.
- The old LAUNCH is not config-independent (it can ask for 128 threads per
  block, which a `WARPS_RESIDENT = 2` build refuses). This is expected.

## 8. C API -- `32I/tests/simt/simt_isa.h`

```c
void     simt_run(void (*kernel)(void*), uint32_t n, void* args);  // LAUNCH.R
uint32_t simt_item_idx(void);    // IDENT 4
uint32_t simt_item_count(void);  // IDENT 5
```

`simt_run` places args in a0 and emits `.insn r 0x5B, 1, 0, x0, kernel, n`.
The comments on `simt_block_idx/block_dim/grid_dim/hw_tid` say they change
with the hardware config. Kernels are still compiled at -O0.

## 9. CRUDA legos move to Work

| lego | item | launch |
|---|---|---|
| `nn_lut8` | one element | `simt_run(lut8_kernel, rows·cols, &args)` |
| `nn_add` / `nn_mul` | one element | `simt_run(eltwise_kernel, rows·cols, &args)` |
| `nn_softmax` | one row | `simt_run(softmax_kernel, rows, &args)` |
| `nn_layernorm` | one row | `simt_run(layernorm_kernel, rows, &args)` |

Each loses its `base` / `count` args fields, its `if (simt_split(i < count))`
guard and its `NN_MAX_*_PER_LAUNCH` chunk loop. `nn.h` loses `NN_THREADS`,
`NN_ROW_THREADS`, `NN_MAX_OUTPUTS_PER_LAUNCH`, `NN_MAX_ROWS_PER_LAUNCH`,
`nn_blocks` and `nn_row_blocks`. The design files (`00-overview.md` section 3
and the four lego files) are updated to match.

**Expected cycles:** about the same as today, slightly lower. The block-size
rule spreads rows over the SMs the way the hand-chosen 32-thread blocks did
(e.g. 256 rows → 4 blocks of 64 instead of 8 of 32: 2 warps per SM either
way), and the per-lane guard's SPLIT/JOIN disappears. `run_vit.py` is rerun
and `report/vit_results.md` gets a before/after table.

## 10. Testing

Real assembled/compiled programs, expected values computed independently in
Python, stderr checked, every host test also on the superscalar CPU at widths
1/2/4/10. Each new piece gets a mutation check (break it on purpose, confirm a
test fails).

- **Item coverage** (`run_grid_tests.py`): a Work kernel writes
  {item_idx, item_count, block_idx, block_dim} for its item. For N = 1, 31, 32,
  33, 127, 128, 129, 1000 and a large N: every item 0..N-1 is written exactly
  once, nothing past N is touched, and block_idx / block_dim follow section 5.
- **N = 0**: no output, 0 device cycles, no stderr.
- **IDENT 4/5 under the old LAUNCH**: equal to global id / grid × block.
- **Dispatch**: an assembly kernel whose cost per block is set by its block
  index (a counted loop, so Python knows each block's exact instruction count).
  Python models next-free-SM dispatch and checks the block → SM map and the
  per-SM cycles. Existing tests whose blocks all cost the same keep their
  round-robin expectations; `run_grid_tests.py`'s `block_sm()` model becomes
  the next-free-SM model.
- **Host / cycle**: a LAUNCH.R case in `tests/cycle/programs/` (device cycles
  are part of the host count); fault and timeout inside a Work launch halt the
  host; funct3 2 still prints "reserved".
- **Config independence** (new `run_config_tests.py`, `make -C 32I
  run-config-tests`): the Makefile builds `run_test` variants with
  `-DNUM_SMS=1/2/4/8 -DWARPS_RESIDENT=2/4/8`. The same compiled Work programs
  (the item-coverage programs, the CRUDA lego tests, and the CRUDA ViT block)
  run on every variant: outputs must be bit-identical, cycles may differ.
- **Tracing**: `scripts/lib/trace_harness.cpp` recognises funct3 1 and shows
  blocks on the SM they really went to; a trace test checks it.
- Regression suites that stay green: `make -C 32I run-simt-tests`,
  `make -C 32I run-cycle-tests`, `CRUDA/run_nn_tests.py`, `run_vit.py`.

## 11. Implementation order

0. `Workforce.h/.cpp` on its own, added to the build lists.
1. IDENT 4/5 and the `BlockLaunch` fields (old LAUNCH only), with tests.
2. Next-free-SM dispatch, `block_sm`, status and trace changes, dispatch test.
3. Workforce, `launch_workforce`, LAUNCH.R in `run_launch`, `simt_run` / item
   API, item-coverage, N = 0, cycle and fault tests.
4. `-D` overrides, config-variant builds, `run_config_tests.py`.
5. `trace_harness.cpp`.
6. CRUDA lego migration, `run_nn_tests.py`, `run_vit.py` before/after, ViT
   in the config test.
7. Docs: `plan.md` ("Grid launch"), `progress.md`, CRUDA design files.

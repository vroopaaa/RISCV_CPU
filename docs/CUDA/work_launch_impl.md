# Work launch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** LAUNCH.R (`0x5B` funct3 1): a program gives only {kernel, N, args}; a
Workforce module splits N into blocks from the hardware config; the
GridLauncher gives each block to the next free SM; the same binary gives the
same results on any `NUM_SMS` / `WARPS_RESIDENT` build. Then the CRUDA GPU
legos move to it.

**Architecture:** `Workforce` (new `Workforce.h/.cpp`, pure arithmetic) →
`GridLauncher::launch_workforce` (dispatch) → `SIMTCore::run_block` (unchanged
apart from two new `BlockLaunch` fields and IDENT selectors 4/5).
`CPU::run_launch` routes funct3 1 there.

**Tech Stack:** C++11 emulator (`32I/`), RV32IM assembly + C at -O0 for
kernels, Python 3 test drivers.

**Spec:** `docs/CUDA/work_launch_plan.md`

## Global Constraints

- Plain loops and own helpers, no std algorithms (RTL designers read the code).
- No commits: the user commits. Each task ends with a green checkpoint instead.
- Tests are real assembled/compiled programs; expected values computed
  independently in Python (never read back from the emulator); stderr checked;
  every host test reruns on the superscalar CPU at widths 1/2/4/10.
- Every new behaviour gets a mutation check: break it on purpose, see a test
  fail, restore it.
- Default config stays `NUM_SMS = 4`, `WARPS_RESIDENT = 4`.
- Block size: `B = min(tpsm, roundup32(ceil(N / nsm)))`, `nb = ceil(N / B)`,
  last block `count = N - (nb-1)·B`, 64-bit arithmetic.
- Dispatch: SM with the fewest cycles so far, tie → lowest SM index, for both
  LAUNCH and LAUNCH.R.
- `N = 0`: nothing runs, 0 device cycles, no stderr.
- IDENT `4 = ITEM_IDX` (`item_base + thread_idx`), `5 = ITEM_COUNT`. Old
  LAUNCH: `item_base = block_id·block_dim`, `item_count = grid_dim·block_dim`.
- C API: `simt_run(kernel, n, args)`, `simt_item_idx()`, `simt_item_count()`.
  Asm macros: `SIMT_RUN entry, n`, `SIMT_ITEM_IDX rd`, `SIMT_ITEM_COUNT rd`.
- `VIT_NUM_BATCHES` in `vit.h` is the user's; don't change it.
- Don't edit `CLAUDE.md` (only on request).

## Review Focus

1. **A second launch after a first** (any mix of LAUNCH / LAUNCH.R / N = 0):
   last-launch state (`block_sm`, item count, block size, `last_num_blocks`)
   must describe the latest launch only → Task 4 `host_work_two` and the N = 0
   case after a real launch.
2. **N just above a multiple** (33, 129, 1000) and **N < 32**: the short last
   block must not run lanes past N → Task 4 item-coverage cases.
3. **A fault or timeout inside LAUNCH.R**: remaining blocks abandoned, host
   halts, marker after the launch never written → Task 4 `host_work_fault`.
4. **N near 2³²**: Workforce must not wrap → Task 1 unit test.
5. **An old-LAUNCH program on a smaller build** (128 threads/block on
   `WARPS_RESIDENT = 2`): refused with the existing error, no crash → Task 5.

---

### Task 1: Workforce module

**Files:**
- Create: `32I/include/Workforce.h`, `32I/src/Workforce.cpp`
- Create: `32I/tests/simt/workforce_test.cpp`
- Modify: `32I/Makefile` (`SIMT_SRCS`, `SIMT_DEPS`, new `run-workforce-test`,
  added to `run-simt-tests`), `scripts/emul:91`, `scripts/assemblyinstruction:181`
  (add `Workforce.cpp` to the `for f in SIMT.cpp GridLauncher.cpp` loops)

**Interfaces:**
- Produces:
  ```cpp
  struct WorkBlock { uint32_t first; uint32_t count; };
  class Workforce {
    public:
      Workforce(uint32_t num_items, uint32_t num_sms, uint32_t threads_per_sm);
      uint32_t  block_size() const;   // B; 0 when num_items == 0
      uint32_t  num_blocks() const;   // nb; 0 when num_items == 0
      WorkBlock block(uint32_t k) const;   // k < num_blocks()
  };
  ```
  Depends on nothing but `<cstdint>`. `threads_per_sm` is assumed a multiple of 32.

- [ ] **Step 1: Write `workforce_test.cpp`** (plain `main`, prints `PASS`/`FAIL`
  per check and `ALL WORKFORCE TESTS PASSED`, exit 1 on any failure — same
  style as `regfile_test.cpp`). Checks:
  - Table, `(N, nsm, tpsm) → (B, nb, last block)`:
    `(1,4,128)→(32,1,{0,1})`, `(33,4,128)→(32,2,{32,1})`,
    `(256,4,128)→(64,4,{192,64})`, `(1000,4,128)→(128,8,{896,104})`,
    `(1000,2,64)→(64,16,{960,40})`, `(100,4,128)→(32,4,{96,4})`,
    `(10,4,128)→(32,1,{0,10})`, `(5,1,256)→(32,1,{0,5})`,
    `(0,4,128)→(0,0)`.
  - Sweep `nsm ∈ {1,2,3,4,8}`, `tpsm ∈ {64,128,256}`, `N ∈ 1..2000`: blocks are
    contiguous from 0, every count is 1..B, every block but the last has count
    B, counts sum to N, B is a multiple of 32 or equals tpsm, B ≤ tpsm.
  - `N = 0xFFFFFFFF, nsm 4, tpsm 128`: B = 128, nb = 33554432, last block
    `{0xFFFFFF80, 127}`.
- [ ] **Step 2:** `make -C 32I run-workforce-test` → fails to build (no `Workforce.h`).
- [ ] **Step 3:** Implement `Workforce.cpp`: compute B and nb in the
  constructor with `uint64_t`; `block(k)` computes first = k·B and the count on
  the fly (no stored list).
- [ ] **Step 4:** `make -C 32I run-workforce-test` → `ALL WORKFORCE TESTS PASSED`.
- [ ] **Step 5: Mutation:** drop the `roundup32` → the table check fails; restore.
- [ ] **Checkpoint:** `make -C 32I run-simt-tests` all green (only the new file was added).

### Task 2: IDENT 4/5 and the BlockLaunch item fields (old LAUNCH)

**Files:**
- Modify: `32I/include/SIMT.h` (`IdentOp`: `IDENT_ITEM_IDX = 4`,
  `IDENT_ITEM_COUNT = 5`; `BlockLaunch` + `item_base`, `item_count`; store them
  per block like `block_dim`), `32I/src/SIMT.cpp` (`exec_ident`,
  `unsupported_name` accepts selectors ≤ `IDENT_ITEM_COUNT`)
- Modify: `32I/src/GridLauncher.cpp` (`launch_grid` fills `item_base =
  i·threads_per_block`, `item_count = nBlocks·threads_per_block`)
- Modify: `32I/tests/simt/grid_tests/simt_macros.inc` (`SIMT_ITEM_IDX rd`,
  `SIMT_ITEM_COUNT rd`), `32I/tests/simt/simt_isa.h` (`simt_item_idx`,
  `simt_item_count`, always_inline like the others)
- Create: `32I/tests/simt/grid_tests/items.s`
- Test: `32I/tests/simt/run_grid_tests.py`

**Interfaces:**
- Produces: `BlockLaunch{entry, block_id, block_dim, grid_dim, args, stack_top,
  item_base, item_count}` (new fields last); macros/C functions above.
- `items.s`: straight-line (no branches) with `kernel` / `kernel_end` symbols.
  `a0` = out base. Writes 5 fields for its item at `out[f·N + item]`,
  `N = ITEM_COUNT`: f0 ITEM_IDX, f1 ITEM_COUNT, f2 BLOCK_IDX, f3 BLOCK_DIM,
  f4 thread_idx.

- [ ] **Step 1: Tests** in `run_grid_tests.py`:
  - `test_items_grid(tpb, nb)` with cases `(1,3) (40,5) (128,9)`: expected
    f0 = `b·tpb+t`, f1 = `tpb·nb`, f2 = b, f3 = tpb, f4 = t; per-SM cycles from
    `(kernel_end-kernel)/4` per warp (as `test_identity`).
  - `BAD_INSTRUCTIONS["ident_sel4"]` → rename `ident_sel6`, word `0x0C00702B`.
- [ ] **Step 2:** `python3 32I/tests/simt/run_grid_tests.py --kernels items_grid bad_instr`
  → `items_grid` fails (selector 4 faults), `ident_sel6` passes.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Same command → PASS.
- [ ] **Step 5: Mutation:** make ITEM_IDX return `thread_idx` only → `items_grid (40,5)` fails; restore.
- [ ] **Checkpoint:** `make -C 32I run-simt-tests` all green.

### Task 3: Next-free-SM dispatch

**Files:**
- Modify: `32I/include/GridLauncher.h`, `32I/src/GridLauncher.cpp`
- Modify: `32I/tests/simt/grid_harness.cpp` (print ` block_sm=<b0>,<b1>,...`
  after `sm_cycles=` in both modes)
- Create: `32I/tests/simt/grid_tests/uneven.s`
- Test: `32I/tests/simt/run_grid_tests.py`

**Interfaces:**
- Produces: private `uint32_t pick_sm() const` (fewest cycles, tie → lowest);
  `std::vector<uint32_t> block_sm_of` (cleared at every launch);
  `uint32_t block_sm(uint32_t k) const`; `status_sm()` lists the blocks whose
  `block_sm_of` is that SM.
- `uneven.s`: `a0` = pointer to a word array `iters[]`; each warp loads
  `iters[block_idx]` and runs a warp-uniform `addi/bnez` loop that many times,
  then `ret`. Symbols `kernel`, `loop`, `loop_end`, `kernel_end` so Python
  computes each warp's exact issue count:
  `(loop-kernel)/4 + 2·iters + (kernel_end-loop_end)/4`.

- [ ] **Step 1: Tests:**
  - Python model `dispatch(block_costs) -> (block_sm list, sm_cycles)`
    implementing the rule independently; `block_sm(b)` (used by `hw_tid` /
    `lane_sp`) becomes "dispatch with equal costs", which is round-robin.
  - `test_uneven(tpb, nb, iters)` cases: `(32, 8, [50,1,1,1,1,1,1,1])` (block 4
    goes to SM 1, not SM 0), `(64, 6, [1,9,3,1,1,1])`; checks `block_sm`,
    `sm_cycles`, `cycles`.
  - `test_c_trace`'s `block -> SM` expectation uses `dispatch`.
- [ ] **Step 2:** `--kernels uneven` → fails (round-robin).
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `make -C 32I run-simt-tests` → all green. If an existing test
  changes, it must be explained by unequal block costs; fix its expectation
  through `dispatch`, never by hardcoding the new numbers.
- [ ] **Step 5: Mutation:** tie → highest index → `uneven` and `identity` fail; restore.

### Task 4: LAUNCH.R end to end

**Files:**
- Modify: `32I/include/GridLauncher.h`, `32I/src/GridLauncher.cpp`
  (`launch_workforce`, last-launch accessors, `status_grid` text)
- Modify: `32I/src/CPU.cpp:583-610` (`run_launch` funct3 1; comments at
  `CPU.cpp:491`, `CPU.h:216`), `32I/include/CPU.h` comments
- Modify: `simt_macros.inc` (`SIMT_RUN entry, n` = `.insn r 0x5B, 1, 0, zero, \entry, \n`),
  `simt_isa.h` (`simt_run`, args in a0 like `simt_launch`)
- Modify: `grid_harness.cpp` (`--work <bin> <entry> <N> <args> <max_issues> <dump_base> <dump_size> <dump_path>`
  prints the same `cycles=… timed_out=… faulted=… sm_cycles=… block_sm=…` line
  plus ` block_size=B num_blocks=nb`)
- Modify: `grid_tests/host_bad_launch.s` (its reserved case → funct3 2)
- Create: `grid_tests/host_work.s` (N from `--defsym N=`, `a0 = RESULT_BASE`,
  `SIMT_RUN` of `items.s`, then writes `MARKER` to `MARKER_ADDR`),
  `grid_tests/host_work_two.s` (LAUNCH.R N1, LAUNCH.R N=0, LAUNCH.R N2 into a
  second base), `grid_tests/host_work_fault.s` (LAUNCH.R of `bad_instr`/`runaway`),
  `grid_tests/c_work.c` (host `main` + C kernel using `simt_item_idx`,
  `simt_item_count`; two `simt_run`s with different N)
- Create: `32I/tests/cycle/programs/launch_work.s`
- Test: `run_grid_tests.py`, `32I/tests/cycle/run_cycle_tests.py`

**Interfaces:**
- Consumes: `Workforce` (Task 1), `pick_sm` / `block_sm_of` (Task 3), item
  fields (Task 2).
- Produces: `uint64_t GridLauncher::launch_workforce(reg_t entry, uint32_t num_items, reg_t args);`
  `bool last_was_work() const; uint32_t last_item_count() const; uint32_t last_block_size() const;`
  (`last_num_blocks()` = nb for a Work launch). BlockLaunch per block:
  `block_id = k, block_dim = count_k, grid_dim = nb, item_base = first_k, item_count = N`.

- [ ] **Step 1: Tests:**
  - Python model `workforce(N, nsm, tpsm)` written from the spec formula.
  - `test_items_work(N)` via `--work`, N ∈ {1, 31, 32, 33, 127, 128, 129, 1000,
    70000}: dump `5·N + 16` words; f0 = i, f1 = N, f2/f3 from the model, f4 =
    i − first of its block; 16 words past the end are 0; `block_size`,
    `num_blocks`, `block_sm`, `sm_cycles` from the models.
  - `test_items_work(0)`: cycles 0, empty `block_sm`, no stderr.
  - `test_host_work(N)` (HOST_TESTS, so also superscalar): N ∈ {1, 33, 1000, 0};
    `check_cpu_cycles(host_instrs, device_cycles, r)`; marker written.
  - `test_host_work_two`: both outputs correct, the N=0 launch adds 0 cycles,
    final `block_sm` is the third launch's.
  - `test_host_work_fault(kernel)` for `bad_instr`, `runaway`: halted, marker
    unwritten, stderr has the SM error and `LAUNCH at pc … failed on the GPU`.
  - `test_host_bad_launch` expects `reserved LAUNCH funct3 2`.
  - `test_c_work(opt)` (C_TESTS + HOST_C_TESTS, `-O0`): through `run_test`
    and `emul`.
  - Cycle test `test_launch_work`: N = 64 runs `identity.s`'s straight-line
    kernel. Workforce gives 2 blocks of 32 on SM 0 and SM 1, so
    `a0 = kernel_len + 2` (against `launch.s`'s `2·kernel_len + 2`).
- [ ] **Step 2:** Run → new tests fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `make -C 32I run-simt-tests run-cycle-tests` → all green.
- [ ] **Step 5: Mutations:** (a) last block gets `block_dim = B` → `items_work 33`
  fails (lanes past N write); (b) `item_base = 0` → `items_work 1000` fails;
  (c) N = 0 goes through to Workforce with an error → `items_work 0` fails. Restore each.

### Task 5: Config overrides and the config-independence test

**Files:**
- Modify: `32I/include/GridLauncher.h` (macro `GPU_NUM_SMS`, default 4, feeds
  the constant `NUM_SMS`), `32I/include/SIMT.h` (macro `SIMT_WARPS_RESIDENT`,
  default 4, feeds `SIMTCore::WARPS_RESIDENT`). The macros need their own
  names: `-DNUM_SMS=8` would rewrite the constant's declaration itself.
  static_asserts: both ≥ 1, `MAX_THREADS_PER_BLOCK <= 256`
- Modify: `32I/Makefile`: pattern target `$(BUILD_DIR)/cfg/run_test_%` where
  `%` = `<sms>_<warps>`, built with
  `-DGPU_NUM_SMS=$(word 1,$(subst _, ,$*)) -DSIMT_WARPS_RESIDENT=$(word 2,$(subst _, ,$*))`;
  `CONFIGS = 1_2 1_4 1_8 2_2 2_4 2_8 4_2 4_4 4_8 8_2 8_4 8_8`;
  `run-config-tests` builds them all and runs the script
- Create: `32I/tests/simt/run_config_tests.py`

**Interfaces:**
- Produces: `build/cfg/run_test_<S>_<W>` emulators; `run_config_tests.py
  [--configs 1_2 4_4 …]`, which builds each program once and runs that same
  `.bin` on every config.

- [ ] **Step 1: Tests** (`run_config_tests.py`):
  - Programs: `host_work.s` (N ∈ {1, 33, 1000, 70000}), `c_work.c`.
  - Each run: halted, a0 = 0 where applicable, no stderr, dump equal to the
    Python expected value **and** byte-identical across all 12 configs.
    Device cycles printed per config (informational; must be > 0 for N > 0).
  - `old_launch_small_build`: `host_launch.s` with 128 threads/block on
    `run_test_4_2` → stderr `threads_per_block 128 out of range 1..64`, no crash.
- [ ] **Step 2:** `make -C 32I run-config-tests` → fails (no `-D` support: every
  build is 4×4 and the small-build case doesn't refuse).
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `make -C 32I -j run-config-tests` → `ALL CONFIG TESTS PASSED`.
- [ ] **Step 5: Mutation:** make `ITEM_IDX` return `block_idx·block_dim + thread_idx`
  → outputs differ across configs (and from expected); restore.
- [ ] **Checkpoint:** `make -C 32I run-simt-tests run-cycle-tests` green.

### Task 6: Trace harness

**Files:**
- Modify: `scripts/lib/trace_harness.cpp` (`launch_text`: for a Work launch,
  `LAUNCH.R <kernel> <N> items in <nb> blocks of <B>`; line 294 accepts funct3
  0 or 1; block lines already carry the real SM from `block_trace_fn`)
- Test: `run_grid_tests.py`

- [ ] **Step 1: Test** `test_c_work_trace(opt)`: `assemblyinstruction -trace` of
  `c_work.c`: one `LAUNCH.R … 1000 items in 8 blocks of 128` line per launch;
  `block … on SM …` lines match `dispatch`; issued per block matches its
  instruction lines.
- [ ] **Step 2:** Run → fails.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `make -C 32I run-simt-tests` → green (old trace tests included).

### Task 7: CRUDA legos on LAUNCH.R

**Files:**
- Modify: `CRUDA/kernels/lut8.c`, `eltwise.c`, `softmax.c`, `layernorm.c`
  (item = element for lut8/eltwise, row for softmax/layernorm; delete
  `base`/`count` fields, the `simt_split(i < count)` guard and the chunk loop;
  `simt_run(kernel, total_or_rows, &args)`)
- Modify: `CRUDA/include/nn.h` (delete `NN_THREADS`, `NN_ROW_THREADS`,
  `NN_MAX_OUTPUTS_PER_LAUNCH`, `NN_MAX_ROWS_PER_LAUNCH`, `nn_blocks`,
  `nn_row_blocks`, and any `-D` of them in `run_nn_tests.py`)
- Modify: `CRUDA/run_nn_tests.py` (`simulate(..., emulator=RUN_TEST)`)
- Modify: `CRUDA/models/sparse_vit_det/run_vit.py` (`--configs S_W …`: runs the
  CRUDA program scalar on each `32I/build/cfg/run_test_S_W`; vit_out and the
  printed text excluding cycle numbers must be identical to the default run)
- Modify: `CRUDA/models/sparse_vit_det/report/vit_results.md` (before/after table)

- [ ] **Step 1: Before numbers:** `python3 CRUDA/models/sparse_vit_det/run_vit.py`
  → save its per-step cycle table to the scratchpad as `before.txt`.
- [ ] **Step 2:** Migrate the four legos and `nn.h`.
- [ ] **Step 3:** `python3 CRUDA/run_nn_tests.py` → all pass (192 today; the
  count drops only by tests of the deleted chunking, each named in the report).
- [ ] **Step 4:** `run_vit.py` → `OUTPUTS MATCH`; outputs equal the
  before-run's vit_out.
- [ ] **Step 5:** `run_vit.py --configs 1_2 2_4 4_4 8_8` → identical outputs on all.
- [ ] **Step 6:** Write the before/after table into `vit_results.md`; GPU-step
  cycles are expected about equal or slightly lower (spec §9). Any step that got
  slower is explained in the report.
- [ ] **Step 7: Mutation:** in `lut8.c` use `simt_global_id()` instead of
  `simt_item_idx()` → `--configs` run differs; restore.

### Task 8: Docs

**Files:**
- Modify: `docs/CUDA/work_launch_plan.md` (status → implemented, note deviations),
  `docs/CUDA/plan.md` ("Grid launch": LAUNCH.R, IDENT 4/5, dispatch rule,
  `-D` config), `docs/CUDA/progress.md` (new section),
  `CRUDA/docs/design/00-overview.md` §3/§4 and `lut8.md`, `eltwise.md`,
  `softmax.md`, `layernorm.md` (launch shape), `scripts/README.md` (trace line)

- [ ] **Step 1:** Update the files.
- [ ] **Step 2: Final check:** `make -C 32I run-simt-tests run-cycle-tests run-config-tests`,
  `python3 CRUDA/run_nn_tests.py`, `run_vit.py` → all green; report the
  numbers to the user.

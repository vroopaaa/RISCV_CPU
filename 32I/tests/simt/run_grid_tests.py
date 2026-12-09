#!/usr/bin/env python3
"""
Grid-launch kernel tests -- same methodology as run_simt_tests.py /
tests/npu/run_npu_tests.py, but the kernels are hand-written ASSEMBLY
(grid_tests/*.s, SIMT ops from grid_tests/simt_macros.inc) so every
instruction the SMs run is visible in the source and the objdump listing.

For each (kernel, threads_per_block, num_blocks) case:
  1. assemble + link the kernel (plus a generated data file when it needs
     input data) with tests/python/link.ld, objcopy to a raw binary;
  2. look up the `kernel` entry (and data) symbols with nm;
  3. run build/grid_harness, which calls GridLauncher::launch_grid directly
     (no host CPU yet -- that is phase C) and dumps a memory region;
  4. diff the dump, the timed_out flag and the per-SM cycle counts against
     values computed independently here in Python.

Usage:
  python3 run_grid_tests.py                     # every case
  python3 run_grid_tests.py --kernels identity vec_add
"""
import argparse
import os
import random
import re
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))  # tests/simt -> 32I

KERNEL_DIR = os.path.join(SCRIPT_DIR, "grid_tests")
BUILD_DIR = os.path.join(KERNEL_DIR, "build")
LINK_LD = os.path.join(PROJECT_ROOT, "tests", "python", "link.ld")
HARNESS = os.path.join(PROJECT_ROOT, "build", "grid_harness")

RISCV_CC = "riscv64-unknown-elf-gcc"
RISCV_OBJCOPY = "riscv64-unknown-elf-objcopy"
RISCV_OBJDUMP = "riscv64-unknown-elf-objdump"
RISCV_NM = "riscv64-unknown-elf-nm"
RISCV_FLAGS = ["-march=rv32im", "-mabi=ilp32", "-nostdlib", "-nostartfiles", "-ffreestanding",
               f"-Wa,-I{KERNEL_DIR}", f"-I{SCRIPT_DIR}"]   # -I: simt_isa.h for the C tests
START_S = os.path.join(PROJECT_ROOT, "tests", "python", "start.s")   # scalar host entry: sp, call main, halt
RUN_TEST = os.path.join(PROJECT_ROOT, "build", "run_test")           # tests/basic/main.cpp -- what emul runs

# Must match the hardware model (include/SIMT.h, include/GridLauncher.h, include/CPU.h).
NUM_SMS = 4
THREADS_PER_WARP = 32
WARPS_RESIDENT = 4
STACK_BYTES_PER_THREAD = 0x400
RAM_BYTES = 64 * 1024 * 1024
HOST_STACK_RESERVE = 0x10000
STACK_TOP = RAM_BYTES - HOST_STACK_RESERVE

RESULT_BASE = 0x100000
DEFAULT_MAX_ISSUES = 1000000
POISON = 0xDEADBEEF


def run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}")
    return result


def parse_dump_file(path):
    """Memory::dump_range's '0xADDR: VALUE' lines -> unsigned 32-bit words in address order."""
    values = []
    with open(path) as f:
        for line in f:
            m = re.match(r"0x([0-9a-fA-F]+):\s*([0-9a-fA-F]+)", line.strip())
            if m:
                values.append(int(m.group(2), 16))
    return values


def build(name, extra_sources=(), sources=None, defsyms=None, c_file=None, opt="-O0"):
    """sources: .s files in grid_tests/ in link order (default: just name.s);
    the first one's .text lands at address 0, where the host CPU starts.
    c_file: a C program instead (host main() + kernels), linked after the
    scalar start.s and compiled at `opt`."""
    os.makedirs(BUILD_DIR, exist_ok=True)
    elf = os.path.join(BUILD_DIR, name + ".elf")
    binf = os.path.join(BUILD_DIR, name + ".bin")
    if c_file:
        srcs = [START_S, os.path.join(KERNEL_DIR, c_file)]
        entry = "_start"
    else:
        srcs = [os.path.join(KERNEL_DIR, f + ".s") for f in (sources or [name])]
        entry = "_start" if sources else "kernel"
    syms = [f"-Wa,--defsym,{k}={v}" for k, v in (defsyms or {}).items()]
    run([RISCV_CC, *RISCV_FLAGS, opt, f"-Wl,-e,{entry}", *syms, "-T", LINK_LD, "-o", elf, *srcs, *extra_sources])
    run([RISCV_OBJCOPY, "-O", "binary", elf, binf])
    with open(os.path.join(BUILD_DIR, name + ".dis"), "w") as f:  # listing for RTL comparison
        f.write(run([RISCV_OBJDUMP, "-d", elf]).stdout)
    symbols = {}
    sizes = {}
    for line in run([RISCV_NM, "-S", elf]).stdout.splitlines():
        parts = line.split()
        if len(parts) == 3:
            symbols[parts[2]] = int(parts[0], 16)
        elif len(parts) == 4:                       # addr size type name
            symbols[parts[3]] = int(parts[0], 16)
            sizes[parts[3]] = int(parts[1], 16)
    symbols["__sizes__"] = sizes
    return binf, symbols


def launch(binf, entry, tpb, nb, args, dump_base, dump_words, max_issues=DEFAULT_MAX_ISSUES, tag="run",
           ram=RAM_BYTES, reserve=HOST_STACK_RESERVE):
    dump_path = os.path.join(BUILD_DIR, f"{tag}.dump.txt")
    proc = run([HARNESS, binf, f"{entry:x}", str(tpb), str(nb), f"{args:x}", str(max_issues),
                f"{dump_base:x}", f"{dump_words * 4:x}", dump_path, f"{ram:x}", f"{reserve:x}"])
    out = proc.stdout
    stderr = proc.stderr
    m = re.search(r"cycles=(\d+) timed_out=(\d) faulted=(\d) sm_cycles=([\d,]+) block_sm=([\d,]*)", out)
    if not m:
        raise RuntimeError(f"harness output not understood:\n{out}")
    return {
        "cycles": int(m.group(1)),
        "timed_out": m.group(2) == "1",
        "faulted": m.group(3) == "1",
        "sm_cycles": [int(x) for x in m.group(4).split(",")],
        "block_sm": [int(x) for x in m.group(5).split(",") if x],
        "dump": parse_dump_file(dump_path)[:dump_words],
        "stderr": stderr,
    }


def launch_work(binf, entry, n, args, dump_base, dump_words, max_issues=DEFAULT_MAX_ISSUES, tag="work"):
    """One GridLauncher::launch_workforce (LAUNCH.R) through grid_harness --work."""
    dump_path = os.path.join(BUILD_DIR, f"{tag}.dump.txt")
    proc = run([HARNESS, "--work", binf, f"{entry:x}", str(n), f"{args:x}", str(max_issues),
                f"{dump_base:x}", f"{dump_words * 4:x}", dump_path])
    m = re.search(r"cycles=(\d+) timed_out=(\d) faulted=(\d) work=(\d) items=(\d+) block_size=(\d+) "
                  r"num_blocks=(\d+) sm_cycles=([\d,]+) block_sm=([\d,]*)", proc.stdout)
    if not m:
        raise RuntimeError(f"harness output not understood:\n{proc.stdout}{proc.stderr}")
    return {
        "cycles": int(m.group(1)), "timed_out": m.group(2) == "1", "faulted": m.group(3) == "1",
        "work": m.group(4) == "1", "items": int(m.group(5)),
        "block_size": int(m.group(6)), "num_blocks": int(m.group(7)),
        "sm_cycles": [int(x) for x in m.group(8).split(",")],
        "block_sm": [int(x) for x in m.group(9).split(",") if x],
        "dump": parse_dump_file(dump_path)[:dump_words],
        "stderr": proc.stderr,
    }


def expected_items(n, out_words):
    """items.s's output for a Work launch over n items, padded with zeros to
    out_words: field f of item i at f*n + i (item, n, block, block size, thread)."""
    b, blocks = workforce(n)
    out = [0] * out_words
    for k, (first, count) in enumerate(blocks):
        for t in range(count):
            i = first + t
            for f, v in enumerate([i, n, k, count, t]):
                out[f * n + i] = v
    return out


# Issue width the host CPU runs with: 0 = the scalar pipeline, n = the
# superscalar pipeline at width n. main() reruns every host test per width.
SS_WIDTH = 0
SS_WIDTHS = [1, 2, 4, 10]


def run_host(binf, dump_base, dump_words, tag, max_cycles=5000000, attach_gpu=True):
    """Boots the host CPU at pc 0 with the GPU attached; the host program
    launches kernels itself through the LAUNCH opcode (0x5B)."""
    tag = f"{tag}_ss{SS_WIDTH}" if SS_WIDTH else tag
    dump_path = os.path.join(BUILD_DIR, f"{tag}.dump.txt")
    cmd = [HARNESS, "--host", binf, str(max_cycles), f"{dump_base:x}", f"{dump_words * 4:x}", dump_path]
    if not attach_gpu:
        cmd.append("no-gpu")
    if SS_WIDTH:
        cmd += ["superscalar", f"width={SS_WIDTH}"]
    proc = run(cmd)
    out = proc.stdout
    m = re.search(r"halted=(\d) cpu_cycles=(\d+) sm_cycles=([\d,]+)", out)
    if not m:
        raise RuntimeError(f"harness output not understood:\n{out}")
    return {
        "halted": m.group(1) == "1",
        "cpu_cycles": int(m.group(2)),
        "sm_cycles": [int(x) for x in m.group(3).split(",")],
        "dump": parse_dump_file(dump_path)[:dump_words],
        "stderr": proc.stderr,
    }


def check_cpu_cycles(host_instrs, device_cycles, r):
    """Straight-line host code: scalar runs one instruction per cycle; the
    superscalar CPU takes between host_instrs/width and host_instrs cycles
    for it. Either way the launch's device cycles are added on top."""
    got = r["cpu_cycles"]
    if not SS_WIDTH:
        return compare("cpu_cycles", [host_instrs + device_cycles], [got])
    lo = device_cycles + (host_instrs + SS_WIDTH - 1) // SS_WIDTH
    hi = device_cycles + host_instrs
    if lo <= got <= hi:
        return True
    print(f"    cpu_cycles: expected {lo}..{hi} (width {SS_WIDTH}), got {got}")
    return False


def read_word(binf_dump, addr, base):
    return binf_dump[(addr - base) // 4]


# ---------------------------------------------------------------------
# Independent model of the hardware mapping (never read back from the emulator).
# ---------------------------------------------------------------------

def dispatch(block_costs):
    """Next-free-SM dispatch: each block, in order, goes to the SM with the
    fewest cycles so far (tie -> lowest SM). Blocks run to completion, so
    that SM is the one that becomes free first. Returns (SM of each block,
    per-SM cycles)."""
    sm_cycles = [0] * NUM_SMS
    where = []
    for cost in block_costs:
        sm = 0
        for s in range(1, NUM_SMS):
            if sm_cycles[s] < sm_cycles[sm]:
                sm = s
        where.append(sm)
        sm_cycles[sm] += cost
    return where, sm_cycles


def block_sm(b):
    """SM of block b when every block costs the same (this is round-robin)."""
    return dispatch([1] * (b + 1))[0][b]


def workforce(n, nsm=NUM_SMS, tpsm=WARPS_RESIDENT * THREADS_PER_WARP):
    """How a Work launch splits n items (docs/CUDA/work_launch_plan.md 5):
    returns (B, [(first, count) per block])."""
    if n == 0:
        return 0, []
    per_sm = -(-n // nsm)
    rounded = -(-per_sm // THREADS_PER_WARP) * THREADS_PER_WARP
    b = min(rounded, tpsm)
    return b, [(f, min(b, n - f)) for f in range(0, n, b)]


def hw_tid(b, t):
    return (block_sm(b) * WARPS_RESIDENT + t // THREADS_PER_WARP) * THREADS_PER_WARP + t % THREADS_PER_WARP


def lane_sp(b, t, stack_top=STACK_TOP):
    return stack_top - (hw_tid(b, t) + 1) * STACK_BYTES_PER_THREAD


def warps_per_block(tpb):
    return (tpb + THREADS_PER_WARP - 1) // THREADS_PER_WARP


def check_stderr(r, expected=()):
    """No error output unless the test expects it: each expected message must
    appear, and no other line may (a stray [Memory Error] from an
    out-of-range access fails the test even if the dump happens to match)."""
    lines = [l for l in r["stderr"].splitlines() if l.strip()]
    ok = True
    for msg in expected:
        if not any(msg in l for l in lines):
            print(f"    stderr: expected a line containing {msg!r}, got {lines[:5]}")
            ok = False
    stray = [l for l in lines if not any(msg in l for msg in expected)]
    for l in stray[:5]:
        print(f"    stderr: unexpected {l!r}")
    return ok and not stray


def compare(what, expected, actual):
    bad = [(i, e, a) for i, (e, a) in enumerate(zip(expected, actual)) if e != a]
    if len(actual) != len(expected):
        bad.append((len(actual), f"{len(expected)} words", f"{len(actual)} words"))
    for i, e, a in bad[:10]:
        print(f"    {what}[{i}]: expected {e:#x}, got {a:#x}" if isinstance(e, int) else f"    {what}: expected {e}, got {a}")
    return not bad


# ---------------------------------------------------------------------
# Kernels. Each returns True on pass.
# ---------------------------------------------------------------------

def test_identity(tpb, nb):
    binf, sym = build("identity")
    total = tpb * nb
    r = launch(binf, sym["kernel"], tpb, nb, RESULT_BASE, RESULT_BASE, 5 * total, tag=f"identity_{tpb}x{nb}")
    expected = [0] * (5 * total)
    for b in range(nb):
        for t in range(tpb):
            gid = b * tpb + t
            for f, v in enumerate([b, tpb, nb, t, hw_tid(b, t)]):
                expected[f * total + gid] = v
    ok = compare("out", expected, r["dump"])
    # Straight-line kernel: every warp issues exactly (kernel_end - kernel)/4 instructions.
    kernel_len = (sym["kernel_end"] - sym["kernel"]) // 4
    want_sm = [0] * NUM_SMS
    for b in range(nb):
        want_sm[block_sm(b)] += warps_per_block(tpb) * kernel_len
    ok &= compare("sm_cycles", want_sm, r["sm_cycles"])
    ok &= compare("cycles", [max(want_sm)], [r["cycles"]])
    ok &= compare("timed_out", [0], [int(r["timed_out"])])
    return ok & check_stderr(r)


def test_items_grid(tpb, nb):
    """IDENT ITEM_IDX / ITEM_COUNT under the old LAUNCH: item = global id,
    count = gridDim * blockDim, so a Work kernel also runs on a plain grid."""
    binf, sym = build("items")
    total = tpb * nb
    r = launch(binf, sym["kernel"], tpb, nb, RESULT_BASE, RESULT_BASE, 5 * total, tag=f"items_grid_{tpb}x{nb}")
    expected = [0] * (5 * total)
    for b in range(nb):
        for t in range(tpb):
            gid = b * tpb + t
            for f, v in enumerate([gid, total, b, tpb, t]):
                expected[f * total + gid] = v
    ok = compare("out", expected, r["dump"])
    kernel_len = (sym["kernel_end"] - sym["kernel"]) // 4
    want_sm = [0] * NUM_SMS
    for b in range(nb):
        want_sm[block_sm(b)] += warps_per_block(tpb) * kernel_len
    ok &= compare("sm_cycles", want_sm, r["sm_cycles"])
    ok &= compare("faulted", [0], [int(r["faulted"])])
    return ok & check_stderr(r)


def test_items_work(n):
    """LAUNCH.R over n items: every item 0..n-1 runs exactly once with the
    right ITEM_IDX / ITEM_COUNT, blocks are as the Workforce rule says (the last
    one short), no lane past n runs (the 16 words after the output stay 0),
    and blocks go to the next free SM."""
    binf, sym = build("items")
    words = 5 * n + 16
    r = launch_work(binf, sym["kernel"], n, RESULT_BASE, RESULT_BASE, words, tag=f"items_work_{n}")
    b, blocks = workforce(n)
    kernel_len = (sym["kernel_end"] - sym["kernel"]) // 4
    where, want_sm = dispatch([warps_per_block(count) * kernel_len for _, count in blocks])
    ok = compare("out", expected_items(n, words), r["dump"])
    ok &= compare("work, items", [1, n], [int(r["work"]), r["items"]])
    ok &= compare("block_size, num_blocks", [b, len(blocks)], [r["block_size"], r["num_blocks"]])
    ok &= compare("block_sm", where, r["block_sm"])
    ok &= compare("sm_cycles", want_sm, r["sm_cycles"])
    ok &= compare("cycles", [max(want_sm)], [r["cycles"]])
    ok &= compare("faulted, timed_out", [0, 0], [int(r["faulted"]), int(r["timed_out"])])
    return ok & check_stderr(r)


def test_stack(tpb, nb, ram=RAM_BYTES, reserve=HOST_STACK_RESERVE):
    """ram/reserve: the host stack reserve is whatever the CPU side passes in,
    and the device stacks start right below it, wherever RAM ends."""
    binf, sym = build("stack")
    total = tpb * nb
    r = launch(binf, sym["kernel"], tpb, nb, RESULT_BASE, RESULT_BASE, 2 * total,
               tag=f"stack_{tpb}x{nb}_{ram:x}_{reserve:x}", ram=ram, reserve=reserve)
    expected = [0] * (2 * total)
    for b in range(nb):
        for t in range(tpb):
            gid = b * tpb + t
            expected[gid] = (gid * gid + gid + 1) & 0xFFFFFFFF
            expected[total + gid] = lane_sp(b, t, ram - reserve)
    return compare("out", expected, r["dump"]) & compare("timed_out", [0], [int(r["timed_out"])]) & check_stderr(r)


def test_vec_add(tpb, nb, n, seed=1):
    total = tpb * nb
    rng = random.Random(seed)
    a = [rng.randrange(0, 1 << 32) for _ in range(total)]
    b = [rng.randrange(0, 1 << 32) for _ in range(total)]
    data = os.path.join(BUILD_DIR, f"vec_add_data_{tpb}x{nb}.s")
    os.makedirs(BUILD_DIR, exist_ok=True)
    with open(data, "w") as f:
        f.write("    .data\n    .globl vec_args\n    .globl vec_c\n    .align 2\n")
        f.write(f"vec_args: .word vec_a, vec_b, vec_c, {n}\n")
        f.write("vec_a: .word " + ", ".join(str(x) for x in a) + "\n")
        f.write("vec_b: .word " + ", ".join(str(x) for x in b) + "\n")
        f.write("vec_c: .word " + ", ".join([str(POISON)] * total) + "\n")
    binf, sym = build("vec_add", [data])
    r = launch(binf, sym["kernel"], tpb, nb, sym["vec_args"], sym["vec_c"], total, tag=f"vec_add_{tpb}x{nb}")
    expected = [((a[i] + b[i]) & 0xFFFFFFFF) if i < n else POISON for i in range(total)]
    return compare("c", expected, r["dump"]) & compare("timed_out", [0], [int(r["timed_out"])]) & check_stderr(r)


def test_uneven(tpb, nb, iters):
    """Blocks of different, exactly known cost: each goes to the SM that is
    free first, not to b % NUM_SMS."""
    data = os.path.join(BUILD_DIR, f"uneven_data_{tpb}x{nb}.s")
    os.makedirs(BUILD_DIR, exist_ok=True)
    with open(data, "w") as f:
        f.write("    .data\n    .globl iters\n    .align 2\n")
        f.write("iters: .word " + ", ".join(str(x) for x in iters) + "\n")
    binf, sym = build("uneven", [data])
    r = launch(binf, sym["kernel"], tpb, nb, sym["iters"], sym["iters"], nb, tag=f"uneven_{tpb}x{nb}")
    head = (sym["loop"] - sym["kernel"]) // 4
    tail = (sym["kernel_end"] - sym["loop_end"]) // 4
    costs = [warps_per_block(tpb) * (head + 2 * it + tail) for it in iters]
    where, want_sm = dispatch(costs)
    ok = compare("block_sm", where, r["block_sm"])
    ok &= compare("sm_cycles", want_sm, r["sm_cycles"])
    ok &= compare("cycles", [max(want_sm)], [r["cycles"]])
    return ok & check_stderr(r)


def test_divergent(tpb, nb):
    binf, sym = build("divergent")
    total = tpb * nb
    r = launch(binf, sym["kernel"], tpb, nb, RESULT_BASE, RESULT_BASE, total, tag=f"divergent_{tpb}x{nb}")
    expected = []
    for gid in range(total):
        t = gid % tpb
        if t % 2 == 1:
            expected.append(gid * 3 + (1000 if t < 16 else 0))
        else:
            expected.append(gid + 100)
    return compare("out", expected, r["dump"]) & compare("timed_out", [0], [int(r["timed_out"])]) & check_stderr(r)


def test_runaway(tpb, nb, cap=500):
    binf, sym = build("runaway")
    r = launch(binf, sym["kernel"], tpb, nb, 0, RESULT_BASE, 1, max_issues=cap, tag=f"runaway_{tpb}x{nb}")
    # Block 0 (on SM 0) burns the whole cap; the rest of the grid is abandoned.
    want_sm = [cap] + [0] * (NUM_SMS - 1)
    return (compare("timed_out", [1], [int(r["timed_out"])]) & compare("sm_cycles", want_sm, r["sm_cycles"])
            & check_stderr(r, ["exceeded", "timed out -- abandoning"]))


MARKER_ADDR = 0x180000
MARKER = 0x600D


def expected_identity(tpb, nb):
    total = tpb * nb
    expected = [0] * (5 * total)
    for b in range(nb):
        for t in range(tpb):
            gid = b * tpb + t
            for f, v in enumerate([b, tpb, nb, t, hw_tid(b, t)]):
                expected[f * total + gid] = v
    return expected


def test_host_launch(tpb, nb, attach_gpu=True):
    """Host CPU launches identity over the grid, then writes a marker.
    CPU cycles = its own instructions (straight line _start.._end, plus the
    halting jump) + the launch's device cycles."""
    binf, sym = build("host_launch", sources=["host_launch", "identity"], defsyms={"TPB": tpb, "NB": nb})
    total = tpb * nb
    words = (MARKER_ADDR - RESULT_BASE) // 4 + 1   # output region .. marker
    r = run_host(binf, RESULT_BASE, words, tag=f"host_launch_{tpb}x{nb}_{int(attach_gpu)}", attach_gpu=attach_gpu)
    host_instrs = (sym["_end"] - sym["_start"]) // 4 + 1
    kernel_len = (sym["kernel_end"] - sym["kernel"]) // 4
    want_sm = [0] * NUM_SMS
    if attach_gpu:
        for b in range(nb):
            want_sm[block_sm(b)] += warps_per_block(tpb) * kernel_len
    out = expected_identity(tpb, nb) if attach_gpu else [0] * (5 * total)
    ok = compare("halted", [1], [int(r["halted"])])
    ok &= compare("out", out, r["dump"][:5 * total])
    ok &= compare("marker", [MARKER], [read_word(r["dump"], MARKER_ADDR, RESULT_BASE)])
    ok &= compare("sm_cycles", want_sm, r["sm_cycles"])
    ok &= check_cpu_cycles(host_instrs, max(want_sm), r)
    ok &= check_stderr(r, [] if attach_gpu else ["no GPU attached"])
    return ok


def test_host_no_gpu(tpb, nb):
    """LAUNCH with no GPU attached: error + no-op, the host carries on."""
    return test_host_launch(tpb, nb, attach_gpu=False)


def test_host_two_launches(tpb, nb, n, seed=2):
    total = tpb * nb
    rng = random.Random(seed)
    a = [rng.randrange(0, 1 << 32) for _ in range(total)]
    b = [rng.randrange(0, 1 << 32) for _ in range(total)]
    data = os.path.join(BUILD_DIR, f"two_launch_data_{tpb}x{nb}.s")
    os.makedirs(BUILD_DIR, exist_ok=True)
    with open(data, "w") as f:
        f.write("    .data\n    .globl vec_args\n    .globl vec_args2\n    .globl vec_c\n    .globl vec_d\n"
                "    .globl host_sum\n    .align 2\n")
        f.write(f"vec_args:  .word vec_a, vec_b, vec_c, {n}\n")
        f.write(f"vec_args2: .word vec_c, vec_b, vec_d, {n}\n")
        f.write("host_sum: .word 0\n")
        f.write("vec_a: .word " + ", ".join(str(x) for x in a) + "\n")
        f.write("vec_b: .word " + ", ".join(str(x) for x in b) + "\n")
        f.write("vec_c: .word " + ", ".join([str(POISON)] * total) + "\n")
        f.write("vec_d: .word " + ", ".join([str(POISON)] * total) + "\n")
    binf, sym = build("host_two_launches", [data], sources=["host_two_launches", "vec_add"],
                      defsyms={"TPB": tpb, "NB": nb})
    base = sym["host_sum"]
    words = (sym["vec_d"] - base) // 4 + total
    r = run_host(binf, base, words, tag=f"host_two_launches_{tpb}x{nb}")
    c = [((a[i] + b[i]) & 0xFFFFFFFF) if i < n else POISON for i in range(total)]
    d = [((a[i] + 2 * b[i]) & 0xFFFFFFFF) if i < n else POISON for i in range(total)]
    ok = compare("halted", [1], [int(r["halted"])])
    ok &= compare("c", c, r["dump"][(sym["vec_c"] - base) // 4:][:total])
    ok &= compare("d", d, r["dump"][(sym["vec_d"] - base) // 4:][:total])
    ok &= compare("host_sum", [sum(d[:n]) & 0xFFFFFFFF], [r["dump"][0]])
    ok &= check_stderr(r)
    return ok


def test_host_work(n):
    """Host CPU runs items.s as Work over n items with LAUNCH.R, then writes a
    marker. CPU cycles = its own instructions + the launch's device cycles."""
    binf, sym = build(f"host_work_{n}", sources=["host_work", "items"], defsyms={"N": n})
    words = (MARKER_ADDR - RESULT_BASE) // 4 + 1
    r = run_host(binf, RESULT_BASE, words, tag=f"host_work_{n}")
    host_instrs = (sym["_end"] - sym["_start"]) // 4 + 1
    kernel_len = (sym["kernel_end"] - sym["kernel"]) // 4
    _, blocks = workforce(n)
    _, want_sm = dispatch([warps_per_block(count) * kernel_len for _, count in blocks])
    ok = compare("halted", [1], [int(r["halted"])])
    ok &= compare("out", expected_items(n, 5 * n + 16), r["dump"][:5 * n + 16])
    ok &= compare("marker", [MARKER], [read_word(r["dump"], MARKER_ADDR, RESULT_BASE)])
    ok &= compare("sm_cycles", want_sm, r["sm_cycles"])
    ok &= check_cpu_cycles(host_instrs, max(want_sm), r)
    return ok & check_stderr(r)


def test_host_work_two(n1, n2):
    """Three LAUNCH.Rs in a row (n1 items, 0 items, n2 items): both outputs are
    right, the empty one adds no cycles, and the GPU reports the last launch."""
    out1, out2 = RESULT_BASE, RESULT_BASE + 0x40000
    binf, sym = build("host_work_two", sources=["host_work_two", "items"],
                      defsyms={"N1": n1, "N2": n2, "OUT1": out1, "OUT2": out2})
    words = (MARKER_ADDR - RESULT_BASE) // 4 + 1
    r = run_host(binf, RESULT_BASE, words, tag="host_work_two")
    host_instrs = (sym["_end"] - sym["_start"]) // 4 + 1
    kernel_len = (sym["kernel_end"] - sym["kernel"]) // 4
    device = 0
    for n in (n1, n2):
        _, blocks = workforce(n)
        _, sm = dispatch([warps_per_block(count) * kernel_len for _, count in blocks])
        device += max(sm)
    o2 = (out2 - RESULT_BASE) // 4
    ok = compare("halted", [1], [int(r["halted"])])
    ok &= compare("out1", expected_items(n1, 5 * n1 + 16), r["dump"][:5 * n1 + 16])
    ok &= compare("out2", expected_items(n2, 5 * n2 + 16), r["dump"][o2:o2 + 5 * n2 + 16])
    ok &= compare("marker", [MARKER], [read_word(r["dump"], MARKER_ADDR, RESULT_BASE)])
    ok &= compare("sm_cycles (last launch)", sm, r["sm_cycles"])
    ok &= check_cpu_cycles(host_instrs, device, r)
    return ok & check_stderr(r)


def test_host_work_fault(n, kernel):
    """A LAUNCH.R that fails on the GPU halts the CPU right after it."""
    defsyms = {"N": n}
    if kernel == "bad_instr":
        defsyms["BAD_WORD"] = BAD_INSTRUCTIONS["launch"][0]
    binf, sym = build(f"host_work_fault_{kernel}", sources=["host_work_fault", kernel], defsyms=defsyms)
    words = (MARKER_ADDR - RESULT_BASE) // 4 + 1
    r = run_host(binf, RESULT_BASE, words, tag=f"host_work_fault_{kernel}")
    host_instrs = (sym["launch_at"] - sym["_start"]) // 4 + 1
    gpu_msg = "unsupported instruction" if kernel == "bad_instr" else "exceeded"
    ok = compare("halted", [1], [int(r["halted"])])
    ok &= compare("marker", [0], [read_word(r["dump"], MARKER_ADDR, RESULT_BASE)])
    ok &= check_cpu_cycles(host_instrs, max(r["sm_cycles"]), r)
    ok &= check_stderr(r, [gpu_msg, "abandoning", f"[CPU Error] LAUNCH at pc {sym['launch_at']:#x} failed on the GPU -- halting"])
    return ok


def test_host_bad_launch(tpb, nb):
    """129 threads/block, 0 blocks and reserved funct3 2: all skipped, host continues."""
    binf, sym = build("host_bad_launch", sources=["host_bad_launch", "identity"])
    words = (MARKER_ADDR - RESULT_BASE) // 4 + 1
    r = run_host(binf, RESULT_BASE, words, tag="host_bad_launch")
    ok = compare("halted", [1], [int(r["halted"])])
    ok &= compare("out", [0] * 64, r["dump"][:64])
    ok &= compare("marker", [MARKER], [read_word(r["dump"], MARKER_ADDR, RESULT_BASE)])
    ok &= compare("sm_cycles", [0] * NUM_SMS, r["sm_cycles"])
    ok &= check_cpu_cycles((sym["_end"] - sym["_start"]) // 4 + 1, 0, r)
    ok &= check_stderr(r, ["threads_per_block 129", "nBlocks 0", "reserved LAUNCH funct3 2"])
    return ok


# Instructions an SM lane can't run: (raw word, name the error message must give).
BAD_INSTRUCTIONS = {
    "launch":      (0x0000005B, "LAUNCH"),       # nested launch from inside a kernel
    "npu":         (0x0000000B, "NPU"),          # custom-0, GPU->NPU handoff not built
    "ecall":       (0x00000073, "SYSTEM"),       # no traps / CSRs anywhere
    "rdcycle":     (0xC0002573, "SYSTEM"),       # the cycle counter is the host CPU's only
    "wspawn":      (0x0000102B, "SIMT_WSPAWN"),  # needs the phase 4 scheduler
    "bar":         (0x0000302B, "SIMT_BAR"),     # needs the phase 4 scheduler
    "ident_sel6":  (0x0C00702B, "SIMT_IDENT"),   # IDENT selector 6 doesn't exist
    "load_f3":     (0x00003003, "LOAD"),         # funct3 3 (LD) isn't RV32
    "store_f3":    (0x00003023, "STORE"),        # funct3 3 (SD) isn't RV32
    "branch_f3":   (0x00002063, "BRANCH"),       # funct3 2 isn't a branch
    "zero_word":   (0x00000000, "unknown"),      # empty memory / jumped into data
}
FENCE = 0x0FF0000F


def test_bad_instr(tpb, nb, bad):
    """The first warp to reach the bad instruction faults: that block stops and
    the rest of the grid is abandoned. Only block 0's warp 0 ran (up to and
    including the bad instruction), so only its lanes wrote 1, and nobody wrote 2."""
    word, name = BAD_INSTRUCTIONS[bad]
    binf, sym = build("bad_instr", defsyms={"BAD_WORD": word})
    total = tpb * nb
    r = launch(binf, sym["kernel"], tpb, nb, RESULT_BASE, RESULT_BASE, total, tag=f"bad_instr_{bad}")
    first_warp = min(tpb, THREADS_PER_WARP)
    expected = [1] * first_warp + [0] * (total - first_warp)
    issued = (sym["bad_at"] - sym["kernel"]) // 4 + 1      # the faulting instruction counts as issued
    ok = compare("out", expected, r["dump"])
    ok &= compare("faulted", [1], [int(r["faulted"])])
    ok &= compare("timed_out", [0], [int(r["timed_out"])])
    ok &= compare("sm_cycles", [issued] + [0] * (NUM_SMS - 1), r["sm_cycles"])
    ok &= check_stderr(r, [f"SM 0 block 0 warp 0 pc {sym['bad_at']:#x}: unsupported instruction {word:#010x} ({name})",
                           "faulted -- abandoning"])
    return ok


def test_fence_ok(tpb, nb):
    """FENCE is a legal no-op on the GPU (memory never reorders in this model)."""
    binf, sym = build("bad_instr", defsyms={"BAD_WORD": FENCE})
    total = tpb * nb
    r = launch(binf, sym["kernel"], tpb, nb, RESULT_BASE, RESULT_BASE, total, tag="fence_ok")
    return (compare("out", [2] * total, r["dump"]) & compare("faulted", [0], [int(r["faulted"])])
            & check_stderr(r))


def test_host_fault(tpb, nb, kernel):
    """A launch that fails on the GPU (fault or timeout) halts the CPU right
    after the LAUNCH: the marker after it is never written."""
    defsyms = {"TPB": tpb, "NB": nb}
    if kernel == "bad_instr":
        defsyms["BAD_WORD"] = BAD_INSTRUCTIONS["launch"][0]
    binf, sym = build("host_fault", sources=["host_fault", kernel], defsyms=defsyms)
    words = (MARKER_ADDR - RESULT_BASE) // 4 + 1
    r = run_host(binf, RESULT_BASE, words, tag=f"host_fault_{kernel}")
    host_instrs = (sym["launch_at"] - sym["_start"]) // 4 + 1   # up to and including the LAUNCH
    gpu_msg = "unsupported instruction" if kernel == "bad_instr" else "exceeded"
    ok = compare("halted", [1], [int(r["halted"])])
    ok &= compare("marker", [0], [read_word(r["dump"], MARKER_ADDR, RESULT_BASE)])
    ok &= check_cpu_cycles(host_instrs, max(r["sm_cycles"]), r)
    ok &= check_stderr(r, [gpu_msg, "abandoning", f"[CPU Error] LAUNCH at pc {sym['launch_at']:#x} failed on the GPU -- halting"])
    return ok


# ---------------------------------------------------------------------
# C programs (phase D): host main() + kernels in one C file, using the
# simt_isa.h API, compiled by the stock gcc at several -O levels.
# ---------------------------------------------------------------------

# -O0 only for now: gcc's optimiser can move code onto the path of lanes that
# SPLIT switched off (see simt_isa.h), so simt_isa.h refuses optimised builds.
C_OPTS = ["-O0"]
EMUL = os.path.join(PROJECT_ROOT, "..", "scripts", "emul")
ASSEMBLYINSTRUCTION = os.path.join(PROJECT_ROOT, "..", "scripts", "assemblyinstruction")


def s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


def run_c(c_file, opt, arrays):
    """Builds c_file at opt, runs it on the host CPU with the GPU attached,
    returns (result, {array name: list of words})."""
    name = f"{c_file[:-2]}{opt}"
    binf, sym = build(name, c_file=c_file, opt=opt)
    sizes = sym["__sizes__"]
    lo = min(sym[a] for a in arrays)
    hi = max(sym[a] + sizes[a] for a in arrays)
    r = run_host(binf, lo, (hi - lo) // 4, tag=name)
    words = {a: r["dump"][(sym[a] - lo) // 4:(sym[a] - lo + sizes[a]) // 4] for a in arrays}
    return r, words


def c_common(r):
    return compare("halted", [1], [int(r["halted"])])


def test_c_vec_add(opt):
    n, threads, blocks, poison = 190, 40, 5, 0xDEADBEEF
    total = threads * blocks
    r, w = run_c("c_vec_add.c", opt, ["vec_c"])
    want = [((i * 3 + 1) + (1000 - i * 7)) & 0xFFFFFFFF if i < n else poison for i in range(total)]
    return c_common(r) & compare("c", want, w["vec_c"]) & check_stderr(r)


def test_c_identity(opt):
    threads, blocks = 40, 9
    r, w = run_c("c_identity.c", opt, ["out_block", "out_thread", "out_bdim", "out_gdim", "out_hw"])
    gids = [(b, t) for b in range(blocks) for t in range(threads)]
    ok = c_common(r)
    ok &= compare("blockIdx", [b for b, t in gids], w["out_block"])
    ok &= compare("threadIdx", [t for b, t in gids], w["out_thread"])
    ok &= compare("blockDim", [threads] * len(gids), w["out_bdim"])
    ok &= compare("gridDim", [blocks] * len(gids), w["out_gdim"])
    ok &= compare("hw_tid", [hw_tid(b, t) for b, t in gids], w["out_hw"])   # also proves block -> SM map
    return ok & check_stderr(r)


def test_c_two_launches(opt):
    n = 64 * 6
    r, w = run_c("c_two_launches.c", opt, ["y", "z", "result"])
    x = [i * 5 - 100 for i in range(n)]
    y = [2 * v + 1 for v in x]
    z = [2 * v for v in y]
    ok = c_common(r)
    ok &= compare("y", [v & 0xFFFFFFFF for v in y], w["y"])
    ok &= compare("z", [v & 0xFFFFFFFF for v in z], w["z"])
    ok &= compare("result", [sum(z) & 0xFFFFFFFF], w["result"])
    return ok & check_stderr(r)


def test_c_relu(opt):
    n = 32 * 7
    r, w = run_c("c_relu.c", opt, ["relu_out"])
    x = [(i * 37) % 201 - 100 for i in range(n)]
    want = [v if v >= 0 else -((-v) // 8) for v in x]     # C division truncates toward zero
    return c_common(r) & compare("out", [v & 0xFFFFFFFF for v in want], w["relu_out"]) & check_stderr(r)


def test_c_bad_launch(opt):
    r, w = run_c("c_bad_launch.c", opt, ["out", "marker"])
    ok = c_common(r)
    ok &= compare("out", [0] * 256, w["out"])
    ok &= compare("marker", [0x600D], w["marker"])
    ok &= compare("sm_cycles", [0] * NUM_SMS, r["sm_cycles"])
    return ok & check_stderr(r, ["threads_per_block 129", "nBlocks 0"])


def test_c_emul(opt):
    """The same vector-add binary through tests/basic/main.cpp (what emul and
    run_test use): the GPU is attached there too, and main's self-check
    returns the number of correct elements in a0."""
    binf, sym = build(f"c_vec_add_emul{opt}", c_file="c_vec_add.c", opt=opt)
    proc = run([RUN_TEST, binf, "5000000"])
    m = re.findall(r"x10: 0x([0-9a-fA-F]+)", proc.stdout)
    halted_ok = "x10" in proc.stdout and m
    got = int(m[-1], 16) if halted_ok else -1
    ok = compare("a0 (correct elements)", [200], [got])
    lines = [l for l in proc.stderr.splitlines() if l.strip()]
    for l in lines[:5]:
        print(f"    stderr: unexpected {l!r}")
    return ok and not lines


C_WORK_N1, C_WORK_N2, C_WORK_PAD, C_WORK_POISON = 1000, 77, 16, 0xDEADBEEF


def test_c_work(opt):
    """c_work.c: two simt_run launches from C (host harness, so also
    superscalar), outputs checked here, and the same binary through run_test
    (emul's harness), whose a0 is main's own count of correct words."""
    r, w = run_c("c_work.c", opt, ["work_out1", "work_out2"])
    ok = c_common(r)
    for name, n in (("work_out1", C_WORK_N1), ("work_out2", C_WORK_N2)):
        want = [((i * 7 + 1) * 3 + n) & 0xFFFFFFFF if i < n else C_WORK_POISON for i in range(n + C_WORK_PAD)]
        ok &= compare(name, want, w[name])
    ok &= check_stderr(r)
    if SS_WIDTH:
        return ok
    binf, _ = build(f"c_work_emul{opt}", c_file="c_work.c", opt=opt)
    proc = run([RUN_TEST, binf, "5000000"])
    m = re.findall(r"x10: 0x([0-9a-fA-F]+)", proc.stdout)
    ok &= compare("a0 (correct words)", [C_WORK_N1 + C_WORK_N2 + 2 * C_WORK_PAD], [int(m[-1], 16) if m else -1])
    lines = [l for l in proc.stderr.splitlines() if l.strip()]
    for l in lines[:5]:
        print(f"    stderr: unexpected {l!r}")
    return ok and not lines


def test_c_opt_guard(opt):
    """An optimised build of a SIMT program must stop with a clear error."""
    try:
        build("c_vec_add_O2", c_file="c_vec_add.c", opt="-O2")
    except RuntimeError as e:
        return "SIMT programs must be compiled at -O0" in str(e) or (print(f"    wrong error: {str(e)[-300:]}") or False)
    print("    -O2 build of a SIMT program was accepted")
    return False


def test_c_run_test_superscalar(opt):
    """run_test (emul's harness) in superscalar mode runs the launch itself:
    main's self-check returns the number of correct elements in a0."""
    binf, sym = build(f"c_vec_add_ss{opt}", c_file="c_vec_add.c", opt=opt)
    proc = run([RUN_TEST, binf, "5000000", "0", "0", "", "superscalar", "4"])
    m = re.findall(r"x10: 0x([0-9a-fA-F]+)", proc.stdout)
    ok = compare("a0 (correct elements)", [200], [int(m[-1], 16) if m else -1])
    ok &= compare("ran superscalar", [True], ["Superscalar issue width: 4" in proc.stdout])
    lines = [l for l in proc.stderr.splitlines() if l.strip()]
    for l in lines[:5]:
        print(f"    stderr: unexpected {l!r}")
    return ok and not lines


def test_c_emul_superscalar(opt):
    """emul -mode superscalar on a GPU program really runs superscalar now."""
    proc = run([EMUL, "32I", os.path.join(KERNEL_DIR, "c_vec_add.c"), "5000000", opt, "-mode", "superscalar"])
    m = re.findall(r"x10: 0x([0-9a-fA-F]+)", proc.stdout)
    ok = compare("a0 (correct elements)", [200], [int(m[-1], 16) if m else -1])
    ok &= compare("ran superscalar", [True], ["Superscalar issue width" in proc.stdout])
    ok &= compare("no scalar fallback note", [False], ["running in scalar mode" in proc.stdout + proc.stderr])
    if "Error" in proc.stderr:
        print(f"    unexpected stderr: {proc.stderr.strip()[:300]}")
        ok = False
    return ok


def run_trace(tag, extra_args=(), c_file="c_vec_add.c"):
    """assemblyinstruction -trace on a copy of c_file (the script writes
    .s/.o next to its source, so keep that out of grid_tests/)."""
    work = os.path.join(BUILD_DIR, f"trace_{tag}")
    os.makedirs(work, exist_ok=True)
    src = os.path.join(work, c_file)
    with open(os.path.join(KERNEL_DIR, c_file)) as f, open(src, "w") as g:
        g.write(f.read())
    trace = os.path.join(work, "trace.txt")
    proc = run([ASSEMBLYINSTRUCTION, src, "-trace", trace, *extra_args])
    with open(trace) as f:
        lines = f.read().splitlines()
    return proc, lines


GPU_LINE = re.compile(r"^\s+\|\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+0x([0-9a-f]+)\s+([0-9a-f]{8})\s+(.*)$")
BLOCK_LINE = re.compile(r"block (\d+) on SM (\d+): (\d+) warps, (\d+) issued")


def test_c_trace(opt):
    """Host trace with the GPU part nested at the LAUNCH line: every issued
    GPU instruction with SM / block / warp / SM-local cycle / pc / lane mask."""
    proc, lines = run_trace("full")
    threads, blocks, n = 40, 5, 190
    ok = True
    launch = [i for i, l in enumerate(lines) if "LAUNCH vec_add 5 blocks x 40 threads" in l]
    ok &= compare("LAUNCH lines", [1], [len(launch)])
    if not launch:
        return False
    gpu = [GPU_LINE.match(l) for l in lines]
    gpu_rows = [m.groups() for m in gpu if m]
    blocks_seen = [BLOCK_LINE.search(l).groups() for l in lines if BLOCK_LINE.search(l)]
    ok &= compare("block -> SM", [(str(b), str(block_sm(b)), "2") for b in range(blocks)],
                  [(b, sm, w) for b, sm, w, _ in blocks_seen])
    # Every block's summary matches its own instruction lines.
    per_block = {}
    for sm, blk, warp, cyc, pc, mask, text in gpu_rows:
        per_block[blk] = per_block.get(blk, 0) + 1
    ok &= compare("issued per block", [int(i) for _, _, _, i in blocks_seen],
                  [per_block.get(b, 0) for b, _, _, _ in blocks_seen])
    # SM-local cycles: each SM counts from 0 on its first block; SM 0 runs blocks 0 then 4 back to back.
    first_cycle = {}
    for sm, blk, warp, cyc, pc, mask, text in gpu_rows:
        first_cycle.setdefault(blk, int(cyc))
    want_first = {"0": 0, "1": 0, "2": 0, "3": 0, "4": per_block.get("0", 0)}
    ok &= compare("first sm_cycle per block", [want_first[b] for b in "01234"], [first_cycle.get(b, -1) for b in "01234"])
    # Lane masks: warp 1 of every block has 8 live lanes; in block 4 they are all >= n, so after SPLIT none are on.
    w1_b0 = [mask for sm, blk, warp, cyc, pc, mask, text in gpu_rows if blk == "0" and warp == "1"]
    ok &= compare("block 0 warp 1 starts with 8 lanes", ["000000ff"], w1_b0[:1])
    b4w1 = [(mask, text) for sm, blk, warp, cyc, pc, mask, text in gpu_rows if blk == "4" and warp == "1"]
    split_at = [i for i, (mask, text) in enumerate(b4w1) if text.startswith("SIMT_SPLIT")]
    ok &= compare("block 4 warp 1 has a SPLIT", [True], [bool(split_at)])
    if split_at:
        ok &= compare("mask at SPLIT", ["000000ff"], [b4w1[split_at[0]][0]])
        ok &= compare("mask after SPLIT", ["00000000"], [b4w1[split_at[0] + 1][0]])
    ok &= compare("SIMT labels instead of .insn", [True], [any(t.startswith("SIMT_BLOCK_IDX") for *_, t in gpu_rows)])
    done = [l for l in lines if "launch done: device cycles" in l]
    ok &= compare("launch done lines", [1], [len(done)])
    busiest = per_block.get("0", 0) + per_block.get("4", 0)
    ok &= compare("device cycles", [f"device cycles {busiest} (busiest: SM 0)"],
                  [re.search(r"device cycles \d+ \(busiest: SM \d+\)", done[0]).group(0) if done else ""])
    # The host resumes: there are host lines after the GPU section.
    end = max(i for i, l in enumerate(lines) if "launch done" in l) if done else len(lines)
    ok &= compare("host lines after the launch", [True], [any(re.match(r"^\d+\t0x", l) for l in lines[end + 1:])])
    return ok


def test_c_trace_summary(opt):
    """-gpu summary: one line per block, no per-instruction GPU lines."""
    proc, lines = run_trace("summary", ["-gpu", "summary"])
    ok = compare("GPU instruction lines", [0], [sum(1 for l in lines if GPU_LINE.match(l))])
    ok &= compare("block lines", [5], [sum(1 for l in lines if BLOCK_LINE.search(l))])
    return ok


def test_c_trace_superscalar(opt):
    """-mode superscalar traces the superscalar pipeline, with the GPU section
    nested under the cycle that issued the LAUNCH (which issues alone)."""
    proc, lines = run_trace("ss", ["-mode", "superscalar"])
    ok = compare("no scalar fallback note", [False], ["running in scalar mode" in proc.stdout + proc.stderr])
    launch = [l for l in lines if "LAUNCH vec_add 5 blocks x 40 threads" in l]
    ok &= compare("one LAUNCH line", [1], [len(launch)])
    ok &= compare("LAUNCH issued alone", [True], [bool(launch) and launch[0].split("\t")[2] == "1"])
    ok &= compare("block lines", [5], [sum(1 for l in lines if BLOCK_LINE.search(l))])
    ok &= compare("GPU instruction lines", [True], [any(GPU_LINE.match(l) for l in lines)])
    ok &= compare("launch done", [1], [sum(1 for l in lines if "launch done" in l)])
    return ok


WORK_LAUNCH_LINE = re.compile(r"LAUNCH\.R scale (\d+) items(?: in (\d+) blocks of (\d+))?(.*)$")


def check_work_trace(lines, full):
    """c_work.c's trace: one LAUNCH.R line per simt_run (1000, 0, 77 items)
    with the Workforce's split; each launch's block lines in order, on the SM
    the dispatch model picks from the blocks' own issued counts; issued per
    block matches its instruction lines."""
    launches = [(i, WORK_LAUNCH_LINE.search(l)) for i, l in enumerate(lines) if WORK_LAUNCH_LINE.search(l)]
    want = []
    for n in (C_WORK_N1, 0, C_WORK_N2):
        b, blocks = workforce(n)
        want.append((str(n), str(len(blocks)), str(b)) if n else ("0", None, None))
    ok = compare("LAUNCH.R lines", want, [m.groups()[:3] for _, m in launches])
    if len(launches) != 3:
        return False
    ok &= compare("empty Work line", [" (nothing to run)"], [launches[1][1].group(4)])
    ok &= compare("no 'refused' on LAUNCH.R", [False], [any("refused" in lines[i] for i, _ in launches)])
    ends = [i for i, l in enumerate(lines) if "launch done" in l or "launch FAULTED" in l or "launch TIMED OUT" in l]
    ok &= compare("launch done lines", [2], [len(ends)])
    if len(ends) != 2:
        return False
    for (start, m), end, n in ((launches[0], ends[0], C_WORK_N1), (launches[2], ends[1], C_WORK_N2)):
        section = lines[start + 1:end]
        _, blocks = workforce(n)
        seen = [BLOCK_LINE.search(l).groups() for l in section if BLOCK_LINE.search(l)]
        issued = [int(x) for _, _, _, x in seen]
        where, sm_cycles = dispatch(issued)
        ok &= compare(f"N={n} blocks", [(str(k), str(where[k]) if k < len(where) else "?", str(warps_per_block(c)))
                                        for k, (_, c) in enumerate(blocks)],
                      [(b, sm, w) for b, sm, w, _ in seen])
        ok &= compare(f"N={n} device cycles", [f"device cycles {max(sm_cycles)}"],
                      [re.search(r"device cycles \d+", lines[end]).group(0)])
        if full:
            rows = [GPU_LINE.match(l).groups() for l in section if GPU_LINE.match(l)]
            per_block = {}
            for sm, blk, *_ in rows:
                per_block[blk] = per_block.get(blk, 0) + 1
            ok &= compare(f"N={n} issued per block", issued, [per_block.get(b, 0) for b, _, _, _ in seen])
            ok &= compare(f"N={n} item labels", [True, True],
                          [any(t.startswith("SIMT_ITEM_IDX") for *_, t in rows),
                           any(t.startswith("SIMT_ITEM_COUNT") for *_, t in rows)])
    return ok


def test_c_work_trace(opt):
    """assemblyinstruction -trace of c_work.c: the LAUNCH.R lines and the
    nested GPU part, scalar and superscalar (where LAUNCH.R issues alone)."""
    proc, lines = run_trace("work", c_file="c_work.c")
    ok = check_work_trace(lines, full=True)
    proc, lines = run_trace("work_ss", ["-mode", "superscalar", "-gpu", "summary"], c_file="c_work.c")
    ok &= check_work_trace(lines, full=False)
    alone = [l.split("\t")[2] for l in lines if WORK_LAUNCH_LINE.search(l)]
    ok &= compare("LAUNCH.R issued alone", ["1", "1", "1"], alone)
    return ok


def test_c_trace_cwd(opt):
    """With no path (or a relative one), the trace is saved in the directory the
    script is run from -- not next to the source file."""
    src_dir = os.path.join(BUILD_DIR, "trace_cwd_src")
    run_dir = os.path.join(BUILD_DIR, "trace_cwd_run")
    for d in (src_dir, run_dir):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            if f.endswith(".txt"):
                os.remove(os.path.join(d, f))
    src = os.path.join(src_dir, "c_vec_add.c")
    with open(os.path.join(KERNEL_DIR, "c_vec_add.c")) as f, open(src, "w") as g:
        g.write(f.read())
    ok = True
    for args, name in ((["-trace"], "c_vec_add.trace.txt"), (["-trace", "mine.txt"], "mine.txt")):
        proc = subprocess.run([ASSEMBLYINSTRUCTION, src, *args, "-gpu", "summary"], cwd=run_dir,
                              capture_output=True, text=True)
        ok &= compare(f"{name} saved in the run directory", [True], [os.path.exists(os.path.join(run_dir, name))])
        ok &= compare(f"{name} not next to the source", [False], [os.path.exists(os.path.join(src_dir, name))])
    return ok


def refused(r):
    """A refused launch runs nothing: 0 cycles, every SM idle, output untouched."""
    return (compare("cycles", [0], [r["cycles"]]) & compare("sm_cycles", [0] * NUM_SMS, r["sm_cycles"])
            & compare("out", [0], r["dump"]) & check_stderr(r, ["[GridLauncher Error]"]))


def test_bad_launch(tpb, nb):
    binf, sym = build("identity")
    return refused(launch(binf, sym["kernel"], tpb, nb, RESULT_BASE, RESULT_BASE, 1, tag=f"bad_{tpb}x{nb}"))


def test_ram_too_small(tpb, nb, ram, reserve):
    """RAM that can't hold the host reserve plus every SM's device stacks is
    refused up front instead of handing out sp values outside RAM."""
    binf, sym = build("identity")
    return refused(launch(binf, sym["kernel"], tpb, nb, RESULT_BASE, RESULT_BASE, 1,
                          tag=f"small_{ram:x}_{reserve:x}", ram=ram, reserve=reserve))


DEVICE_STACKS = NUM_SMS * WARPS_RESIDENT * THREADS_PER_WARP * STACK_BYTES_PER_THREAD  # 512KB

# (kernel, threads_per_block, num_blocks, extra args) -- block counts wrap NUM_SMS,
# thread counts cover a single lane, one full warp, a partial last warp and a full block.
CASES = [
    ("identity",  1,   3,  {}),
    ("identity",  32,  1,  {}),
    ("identity",  40,  4,  {}),
    ("identity",  40,  5,  {}),
    ("identity",  128, 9,  {}),
    ("items_grid", 1,   3,  {}),
    ("items_grid", 40,  5,  {}),
    ("items_grid", 128, 9,  {}),
    ("stack",     40,  5,  {}),
    ("stack",     128, 4,  {}),
    ("stack",     40,  5,  {"ram": 2 * 1024 * 1024, "reserve": 0x8000}),   # other RAM size + reserve
    ("stack",     40,  5,  {"ram": 0x180000, "reserve": 0x180000 - DEVICE_STACKS}),  # exactly fits
    ("vec_add",   40,  5,  {"n": 190}),   # last block partly out of range
    ("vec_add",   128, 9,  {"n": 1000}),
    ("uneven",    32,  8,  {"iters": [50, 1, 1, 1, 1, 1, 1, 1]}),   # block 4 -> SM 1, not SM 0
    ("uneven",    64,  6,  {"iters": [1, 9, 3, 1, 1, 1]}),
    ("divergent", 32,  1,  {}),
    ("divergent", 40,  5,  {}),
    ("runaway",   32,  8,  {}),
    # Refused launches (plan 4.1 validation + the RAM-size check).
    ("bad_launch", 0,   1,     {}),
    ("bad_launch", 129, 1,     {}),
    ("bad_launch", 32,  0,     {}),
    ("bad_launch", 32,  65536, {}),
    ("ram_too_small", 32, 1, {"ram": 0x200000, "reserve": 0x300000}),                          # reserve > RAM
    ("ram_too_small", 32, 1, {"ram": 0x200000, "reserve": 0x200000 - DEVICE_STACKS + 4}),     # 4 bytes short
    # Host CPU launches through the LAUNCH opcode (0x5B) -- phase C.
    ("host_launch",       1,   3, {}),
    ("host_launch",       40,  5, {}),
    ("host_launch",       128, 9, {}),
    ("host_two_launches", 40,  5, {"n": 190}),
    ("host_bad_launch",   0,   0, {}),
    ("host_no_gpu",       40,  5, {}),
    # Instructions the GPU can't run: fault, stop the block, abandon the grid.
    *[("bad_instr", 40, 5, {"bad": bad}) for bad in BAD_INSTRUCTIONS],
    ("fence_ok",          40,  5, {}),
    # ... and the CPU halts when a launch comes back failed.
    ("host_fault",        40,  5, {"kernel": "bad_instr"}),
    ("host_fault",        32,  3, {"kernel": "runaway"}),
]
# C programs, each at every C_OPTS level: (test name, opt).
C_CASES = [(name, opt) for name in ["c_vec_add", "c_identity", "c_two_launches", "c_relu",
                                    "c_bad_launch", "c_emul", "c_opt_guard", "c_run_test_superscalar",
                                    "c_emul_superscalar", "c_trace", "c_trace_summary",
                                    "c_trace_superscalar", "c_trace_cwd", "c_work", "c_work_trace"] for opt in C_OPTS]
# Host-CPU tests (they boot the CPU) -- rerun on the superscalar pipeline at every SS_WIDTHS width.
HOST_TESTS = {"host_launch", "host_two_launches", "host_bad_launch", "host_no_gpu", "host_fault"}
HOST_C_TESTS = {"c_vec_add", "c_identity", "c_two_launches", "c_relu", "c_bad_launch", "c_work"}
TESTS = {"identity": test_identity, "items_grid": test_items_grid, "stack": test_stack, "vec_add": test_vec_add,
         "divergent": test_divergent, "uneven": test_uneven, "runaway": test_runaway,
         "bad_launch": test_bad_launch, "ram_too_small": test_ram_too_small,
         "host_launch": test_host_launch, "host_two_launches": test_host_two_launches,
         "host_bad_launch": test_host_bad_launch, "host_no_gpu": test_host_no_gpu,
         "bad_instr": test_bad_instr, "fence_ok": test_fence_ok, "host_fault": test_host_fault}
C_TESTS = {"c_vec_add": test_c_vec_add, "c_identity": test_c_identity, "c_two_launches": test_c_two_launches,
           "c_relu": test_c_relu, "c_bad_launch": test_c_bad_launch, "c_emul": test_c_emul,
           "c_opt_guard": test_c_opt_guard, "c_run_test_superscalar": test_c_run_test_superscalar,
           "c_emul_superscalar": test_c_emul_superscalar, "c_trace": test_c_trace,
           "c_trace_summary": test_c_trace_summary, "c_trace_superscalar": test_c_trace_superscalar,
           "c_trace_cwd": test_c_trace_cwd, "c_work": test_c_work, "c_work_trace": test_c_work_trace}

# Work launches (LAUNCH.R): (test name, keyword args).
WORK_CASES = [
    *[("items_work", {"n": n}) for n in (1, 31, 32, 33, 127, 128, 129, 1000, 70000, 0)],
    *[("host_work", {"n": n}) for n in (1, 33, 1000, 0)],
    ("host_work_two",   {"n1": 100, "n2": 300}),
    ("host_work_fault", {"n": 200, "kernel": "bad_instr"}),
    ("host_work_fault", {"n": 200, "kernel": "runaway"}),
]
WORK_TESTS = {"items_work": test_items_work, "host_work": test_host_work,
              "host_work_two": test_host_work_two, "host_work_fault": test_host_work_fault}
HOST_WORK_TESTS = {"host_work", "host_work_two", "host_work_fault"}


def main():
    parser = argparse.ArgumentParser(description="Run grid-launch assembly kernel tests.")
    every = sorted(TESTS) + sorted(C_TESTS) + sorted(WORK_TESTS)
    parser.add_argument("--kernels", nargs="+", choices=every, default=every)
    args = parser.parse_args()

    passed = failed = 0
    for name, tpb, nb, extra in CASES:
        if name not in args.kernels:
            continue
        label = f"{name} {tpb} threads x {nb} blocks"
        try:
            ok = TESTS[name](tpb, nb, **extra)
        except Exception as e:
            print(f"  [{label}] Exception: {e}")
            ok = False
        print(f"{'PASS' if ok else 'FAIL'}: {label}")
        passed += ok
        failed += not ok
    for name, opt in C_CASES:
        if name not in args.kernels:
            continue
        label = f"{name} {opt}"
        try:
            ok = C_TESTS[name](opt)
        except Exception as e:
            print(f"  [{label}] Exception: {e}")
            ok = False
        print(f"{'PASS' if ok else 'FAIL'}: {label}")
        passed += ok
        failed += not ok
    for name, kw in WORK_CASES:
        if name not in args.kernels:
            continue
        label = f"{name} " + " ".join(f"{k}={v}" for k, v in kw.items())
        try:
            ok = WORK_TESTS[name](**kw)
        except Exception as e:
            print(f"  [{label}] Exception: {e}")
            ok = False
        print(f"{'PASS' if ok else 'FAIL'}: {label}")
        passed += ok
        failed += not ok

    # Same host programs on the superscalar pipeline: same results expected.
    global SS_WIDTH
    for width in SS_WIDTHS:
        SS_WIDTH = width
        runs = [(n, f"{n} {tpb} threads x {nb} blocks", lambda n=n, tpb=tpb, nb=nb, extra=extra: TESTS[n](tpb, nb, **extra))
                for n, tpb, nb, extra in CASES if n in HOST_TESTS]
        runs += [(n, f"{n} {opt}", lambda n=n, opt=opt: C_TESTS[n](opt)) for n, opt in C_CASES if n in HOST_C_TESTS]
        runs += [(n, f"{n} " + " ".join(f"{k}={v}" for k, v in kw.items()), lambda n=n, kw=kw: WORK_TESTS[n](**kw))
                 for n, kw in WORK_CASES if n in HOST_WORK_TESTS]
        for name, label, fn in runs:
            if name not in args.kernels:
                continue
            label = f"{label} [superscalar width {width}]"
            try:
                ok = fn()
            except Exception as e:
                print(f"  [{label}] Exception: {e}")
                ok = False
            print(f"{'PASS' if ok else 'FAIL'}: {label}")
            passed += ok
            failed += not ok
    SS_WIDTH = 0

    print(f"\n{passed}/{passed + failed} passed")
    print("ALL GRID TESTS PASSED" if failed == 0 else "SOME GRID TESTS FAILED")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()

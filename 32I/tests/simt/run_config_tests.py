#!/usr/bin/env python3
"""Config independence (docs/CUDA/work_launch_plan.md section 7).

Each program is built ONCE; that same .bin then runs on every emulator build
32I/build/cfg/run_test_<S>_<W> (S SMs, W warps per SM, set with
-DGPU_NUM_SMS / -DSIMT_WARPS_RESIDENT -- `make -C 32I run-config-tests`).

A Work program that only uses its item index / item count must give the same
bytes on every config. items.s also writes its block fields (block index,
block size, thread index); those MUST change with the config -- they are
checked against the Python Workforce model for that config, which shows the
split really adapted while the item fields stayed put.

Expected values come from the Python models here, never from the emulator.
"""
import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import run_grid_tests as g

CONFIGS = ["1_2", "1_4", "1_8", "2_2", "2_4", "2_8", "4_2", "4_4", "4_8", "8_2", "8_4", "8_8"]
CFG_BUILD = os.path.join(g.PROJECT_ROOT, "build", "cfg")
OUT_DIR = os.path.join(g.BUILD_DIR, "cfg")
MAX_CYCLES = 50000000
GUARD = 16                         # zero words after items.s's output no item may touch
HOST_WORK_NS = [1, 33, 1000, 70000]


def emulator(cfg):
    return os.path.join(CFG_BUILD, f"run_test_{cfg}")


def shape(cfg):
    """'S_W' -> (number of SMs, threads per SM)."""
    s, w = (int(x) for x in cfg.split("_"))
    return s, w * g.THREADS_PER_WARP


def dispatch(block_costs, nsm):
    """Next-free-SM dispatch on nsm SMs (tie -> lowest); returns per-SM cycles."""
    sm_cycles = [0] * nsm
    for cost in block_costs:
        sm = 0
        for s in range(1, nsm):
            if sm_cycles[s] < sm_cycles[sm]:
                sm = s
        sm_cycles[sm] += cost
    return sm_cycles


def run_on(cfg, binf, dump_base, dump_words, tag):
    """Runs binf on config cfg's run_test (scalar host). Returns pc, cycles,
    a0, the dumped words, stderr."""
    os.makedirs(OUT_DIR, exist_ok=True)
    dump_path = os.path.join(OUT_DIR, f"{tag}_{cfg}.dump.txt")
    if os.path.exists(dump_path):
        os.remove(dump_path)
    proc = subprocess.run([emulator(cfg), binf, str(MAX_CYCLES), f"{dump_base:x}", f"{dump_words * 4:x}", dump_path],
                          capture_output=True, text=True)
    out = proc.stdout
    pc = re.findall(r"PC: 0x([0-9a-fA-F]+)", out)
    cyc = re.findall(r"Cycles: (\d+)", out)
    a0 = re.findall(r"x10: 0x([0-9a-fA-F]+)", out)
    return {
        "rc": proc.returncode,
        "pc": int(pc[-1], 16) if pc else -1,
        "cycles": int(cyc[-1]) if cyc else -1,
        "a0": int(a0[-1], 16) if a0 else -1,
        "dump": g.parse_dump_file(dump_path)[:dump_words] if os.path.exists(dump_path) else [],
        "stderr": proc.stderr,
    }


def run_all(configs, binf, dump_base, dump_words, tag):
    with ThreadPoolExecutor(max_workers=len(configs)) as pool:
        futs = {c: pool.submit(run_on, c, binf, dump_base, dump_words, tag) for c in configs}
        return {c: f.result() for c, f in futs.items()}


def common(cfg, r, end):
    """Ran to the halt loop, exit code 0, no error output."""
    ok = g.compare(f"{cfg} exit code", [0], [r["rc"]])
    ok &= g.compare(f"{cfg} halted at _end", [end], [r["pc"]])
    ok &= g.check_stderr(r)
    return ok


def same_bytes(what, configs, words_of):
    """words_of(cfg) must be identical on every config."""
    ref = configs[0]
    ok = True
    for c in configs[1:]:
        if words_of(c) != words_of(ref):
            diff = [i for i, (a, b) in enumerate(zip(words_of(ref), words_of(c))) if a != b]
            print(f"    {what}: config {c} differs from {ref} ({len(diff)} words, first at {diff[:1]})")
            ok = False
    return ok


def test_host_work(configs, n):
    """host_work.s + items.s over n items: item fields identical on every
    config, block fields follow that config's Workforce split, device cycles
    follow that config's dispatch."""
    out_words = 5 * n + GUARD
    marker_addr = g.RESULT_BASE + out_words * 4       # right after the guard words
    binf, sym = g.build(f"cfg_host_work_{n}", sources=["host_work", "items"],
                        defsyms={"N": n, "MARKER_ADDR": marker_addr})
    res = run_all(configs, binf, g.RESULT_BASE, out_words + 1, f"host_work_{n}")
    host_instrs = (sym["_end"] - sym["_start"]) // 4 + 1
    kernel_len = (sym["kernel_end"] - sym["kernel"]) // 4

    ok = True
    item_part = {}
    for c in configs:
        r = res[c]
        nsm, tpsm = shape(c)
        ok &= common(c, r, sym["_end"])
        b, blocks = g.workforce(n, nsm, tpsm)
        want = [0] * out_words
        for k, (first, count) in enumerate(blocks):
            for t in range(count):
                for f, v in enumerate([first + t, n, k, count, t]):
                    want[f * n + first + t] = v
        ok &= g.compare(f"{c} out", want + [g.MARKER], r["dump"])
        # Item-only words: fields 0/1, the guard and the marker.
        item_part[c] = r["dump"][:2 * n] + r["dump"][5 * n:]
        device = r["cycles"] - host_instrs
        want_dev = max(dispatch([g.warps_per_block(cnt) * kernel_len for _, cnt in blocks], nsm))
        ok &= g.compare(f"{c} device cycles", [want_dev], [device])
        r["info"] = f"B={b} nb={len(blocks)} dev={device}"
    ok &= same_bytes("item fields", configs, lambda c: item_part[c])
    print("    " + "  ".join(f"{c}: {res[c].get('info', '?')}" for c in configs))
    return ok


C_WORK_ARRAYS = ["work_out1", "work_out2"]


def test_c_work(configs):
    """c_work.c (simt_run from C, item index/count only): the whole output
    region byte-identical on every config, right values, a0 = 1109."""
    binf, sym = g.build("cfg_c_work", c_file="c_work.c")
    sizes = sym["__sizes__"]
    lo = min(sym[a] for a in C_WORK_ARRAYS)
    hi = max(sym[a] + sizes[a] for a in C_WORK_ARRAYS)
    res = run_all(configs, binf, lo, (hi - lo) // 4, "c_work")
    ok = True
    for c in configs:
        r = res[c]
        ok &= common(c, r, sym["_end"])
        ok &= g.compare(f"{c} a0 (correct words)", [g.C_WORK_N1 + g.C_WORK_N2 + 2 * g.C_WORK_PAD], [r["a0"]])
        for name, n in (("work_out1", g.C_WORK_N1), ("work_out2", g.C_WORK_N2)):
            off = (sym[name] - lo) // 4
            want = [((i * 7 + 1) * 3 + n) & 0xFFFFFFFF if i < n else g.C_WORK_POISON for i in range(n + g.C_WORK_PAD)]
            ok &= g.compare(f"{c} {name}", want, r["dump"][off:off + n + g.C_WORK_PAD])
    ok &= same_bytes("output region", configs, lambda c: res[c]["dump"])
    print("    " + "  ".join(f"{c}: cycles={res[c]['cycles']}" for c in configs))
    return ok


def test_old_launch_small_build(configs):
    """Old LAUNCH with 128 threads/block on a 2-warp build (64 threads per
    SM): refused with the usual error, the host carries on, no crash."""
    cfg = "4_2"
    if cfg not in configs:
        print(f"    skipped: {cfg} not in --configs")
        return True
    binf, sym = g.build("cfg_host_launch_128x1", sources=["host_launch", "identity"], defsyms={"TPB": 128, "NB": 1})
    r = run_on(cfg, binf, g.MARKER_ADDR, 1, "host_launch_128x1")
    ok = g.compare("exit code", [0], [r["rc"]])
    ok &= g.compare("halted at _end", [sym["_end"]], [r["pc"]])
    ok &= g.compare("marker", [g.MARKER], r["dump"])
    ok &= g.check_stderr(r, ["threads_per_block 128 out of range 1..64"])
    return ok


def main():
    parser = argparse.ArgumentParser(description="Run the same binaries on every GPU config build.")
    parser.add_argument("--configs", nargs="+", default=CONFIGS)
    args = parser.parse_args()
    missing = [c for c in args.configs if not os.path.exists(emulator(c))]
    if missing:
        print("missing emulator builds: " + ", ".join(emulator(c) for c in missing) +
              "\n(build them with: make -C 32I run-config-tests)")
        sys.exit(1)

    tests = [(f"host_work N={n}", lambda n=n: test_host_work(args.configs, n)) for n in HOST_WORK_NS]
    tests += [("c_work", lambda: test_c_work(args.configs)),
              ("old_launch_small_build", lambda: test_old_launch_small_build(args.configs))]
    passed = failed = 0
    for label, fn in tests:
        try:
            ok = fn()
        except Exception as e:
            print(f"  [{label}] Exception: {e}")
            ok = False
        print(f"{'PASS' if ok else 'FAIL'}: {label} on {len(args.configs)} configs")
        passed += ok
        failed += not ok
    print(f"\n{passed}/{passed + failed} passed")
    print("ALL CONFIG TESTS PASSED" if failed == 0 else "SOME CONFIG TESTS FAILED")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()

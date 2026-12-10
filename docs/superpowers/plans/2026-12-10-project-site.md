# RSVP Project Site Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A 12-page static site in `site/` that explains RSVP to newcomers and developers, runs the real emulator in the browser, and is published from this repo's `gh-pages` branch.

**Architecture:** Hand-written HTML pages share one stylesheet and one script. The C++ emulator is compiled to WebAssembly, embedded in a JavaScript file, and run in a worker made from a Blob, so it also works from `file://`. Check scripts in `site/tools/` hold the site to the repo: links, names, code excerpts, numbers and emulator results.

**Tech Stack:** HTML, CSS, plain JavaScript; Emscripten (`~/emsdk`, outside the repo); Python 3 standard library for checks; Node 24 + `puppeteer-core` with the installed Chrome for browser tests.

**Spec:** `docs/superpowers/specs/2026-12-10-project-site-design.md`

## Global Constraints

- No people's names in any published file. The GitHub username appears only inside repo and site URLs.
- Nothing is loaded from another server. Every page works opened from disk and under `/RISCV_CPU/`.
- No framework and no site generator.
- `32I/`, `32IV/`, `CRUDA/` and `scripts/` are not edited.
- Code excerpts and source links are pinned to commit `8c548b6` (`REF`), so line numbers cannot drift.
- Every cycle count, speedup and test count has a source (see Task 1, facts).
- Unfinished work is named as unfinished: 32IV vector arithmetic, WSPAWN/BAR and the warp scheduler. Any page with NPU cycles says they are lower bounds.
- Colours (from the deck): navy `#14213D`-range text and panels, blue = NPU, teal = GPU, amber = highlight only.
- Writing: plain words, each term explained where it first appears on that page.
- Test suites run in a throwaway `git worktree` of `8c548b6` in the scratchpad, so the user's tree stays clean.
- **No commits and no pushes** without the user's go-ahead; each task ends with a green checkpoint.
- **After each task: report it in plain words and pause before the next.**

## Review Focus

1. **Demo opened by double-click with no network:** it must run, not show a worker or fetch error → Task 3.
2. **Run pressed again, or the program changed, during a run:** the old run ends and its output never mixes with the new one → Task 3.
3. **Slide on a 4:3 projector or a phone:** it scales to fit, with nothing cut off → Task 5.
4. **JavaScript blocked or failing:** text, menu and links still work; interactive figures leave a readable static version → Tasks 1, 4, 7, 9.
5. **Blank, zero, negative or huge N in the Workforce figure:** a clear message, never a frozen page → Task 9.

## File map

| Path under `site/` | Responsibility |
|---|---|
| `*.html`, `code/*.html` | One page each, as named in the spec |
| `assets/site.css`, `assets/site.js` | All shared styling; mobile menu and copy buttons |
| `assets/fonts/` | Noto Serif, Noto Sans, Noto Sans Mono subsets (`.woff2`) and their licence |
| `assets/about.js`, `window.js`, `workforce.js` | One interactive figure each |
| `demo/engine.js` | Generated: emulator + worker code as a string |
| `demo/programs/<id>.js`, `demo/recorded.js` | Generated: program binary + source; results of native runs |
| `demo/demo.js` | Demo page controls |
| `tools/` | Not published: wrapper, build, checks, publish script |

---

### Task 1: Site shell, front page and static checker

**Files:**
- Create: `site/index.html`, `site/assets/site.css`, `site/assets/site.js`, `site/assets/fonts/*`
- Create: `site/tools/check_site.py`, `site/tools/facts.json`, `site/.gitignore` (`tools/names.txt`, `tools/node_modules/`)

**Interfaces:**
- Produces: the page shell every page copies: `<header class="top">` with `<nav aria-label="Main">` (Home, About, Architecture, Code, CRUDA, Demo, Timeline; `aria-current="page"` on its own), `<main id="main">`, `<nav class="next">` with onward links, `<footer>`. The nav is written in the HTML, not added by script.
- Produces: `<pre data-src="32I/src/CPU.cpp" data-lines="1158-1169">` for excerpts and `<span data-fact="vit-cruda-scalar">1,735,945</span>` for numbers.
- Produces: `facts.json` = `{id: {"value": str, "source": path, "contains": str}}`. `source` is a repo path at `REF`, or a file in `site/tools/measured/`.
- Produces: `python3 site/tools/check_site.py [--only PAGE]`, exit 0 when clean. Dict `REQUIRED = {page: [element ids]}`; each later page task adds its line.

- [ ] **Step 1: Write `check_site.py`** with one function per rule, each returning a list of `file: problem` strings:
  - `check_links`: every internal `href`/`src` and `#anchor` resolves, matching case exactly.
  - `check_external`: no `http(s)` in any `src`, stylesheet link, CSS `url()` or `@import`. Only `<a href>` may leave the site.
  - `check_nav`: the nav is the same on every page apart from `../` and `aria-current`.
  - `check_names`: no word from `git log --format=%an` or the git-ignored `tools/names.txt` in any published file, ignoring case.
  - `check_excerpts`: each `data-src` block equals those lines of `git show 8c548b6:<path>`.
  - `check_facts`: each `data-fact` text equals its `value`, and `contains` is found in `source`. Any other text outside `<pre>` matching `\d{1,3}(,\d{3})+|\d+(\.\d+)?×(?!\s?\d)` is a problem.
  - `check_required`: each page exists and has its `REQUIRED` ids, one `h1`, a `title`, a `meta description` and a `lang`.
- [ ] **Step 2: Prove each rule can fail.** `check_site.py --self-test` writes a temp page breaking one rule at a time and asserts that exactly that rule reports it. Expected: `7/7 rules catch a broken page`.
- [ ] **Step 3: Run `check_site.py`** with `REQUIRED = {"index.html": ["choose"]}`. Expected: FAIL, `index.html: missing`.
- [ ] **Step 4: Make the fonts** with `pyftsubset` from `/usr/share/fonts/truetype/noto/` (Serif Bold; Sans Regular and Bold; Mono Regular), Latin plus `× → ← ≤ ≥ · — – … ᵀ √ ⌈ ⌉`. Include the licence text.
- [ ] **Step 5: Write the shell, the CSS and `index.html`.** The `h1` is `RSVP`, followed by one sentence saying it is an emulator of a small RISC-V computer with a matrix unit and a GPU, built to run neural networks. Section `#choose` is headed `What do you want to know?` and has six cards:

  | Card title | Opens |
  |---|---|
  | What is this project? | `about.html` |
  | Show me the whole architecture | `architecture.html` |
  | I want the codebase in detail | `code/index.html` |
  | I want to use CRUDA | `cruda.html` |
  | Let me try it | `demo.html` |
  | How did it get here? | `timeline.html` |

- [ ] **Step 6: Run `check_site.py --only index.html`.** Expected: only links to pages not yet written are listed. Look at screenshots at 390, 1366 and 1920 px wide.

### Task 2: The emulator in WebAssembly

**Files:**
- Create: `site/tools/emu_wrapper.cpp`, `site/tools/build_demo.py`, `site/tools/worker_glue.js`, `site/tools/programs/npu_matmul.c`
- Create (generated): `site/demo/engine.js`, `site/demo/programs/{fib,npu,vadd,vit}.js`, `site/demo/recorded.js`
- Test: `site/tools/check_demo.mjs`

**Interfaces:**
- Produces, C side: `int emu_load(const uint8_t* bin, uint32_t size)`; `void emu_mode(int superscalar, int width)`; `int emu_run(uint32_t steps)` (1 = halted); `double emu_cycles()`; `const char* emu_state()` (the text of `CPU::print_state()`); `const char* emu_take_output()`; `const char* emu_take_errors()`.
- Produces, worker messages. In: `{bin: ArrayBuffer, superscalar: bool, width: int, maxCycles: number}`. Out: `{type:"output", text}`, `{type:"progress", cycles}`, `{type:"done", cycles, regs: uint32[32], errors, halted, ms}`, `{type:"error", message}`.
- Produces, page globals: `RSVP_ENGINE` (worker source string) and `RSVP_PROGRAMS[id] = {title, file, source, command, bin, expectedA0, note}` (`bin` in base64).
- Produces: `RSVP_RECORDED[id][mode] = {cycles, regs, output}`, `mode` being `scalar`, `w1`, `w2`, `w4` or `w10`.

- [ ] **Step 1: Install Emscripten** in `~/emsdk` (`git clone https://github.com/emscripten-core/emsdk`, then `./emsdk install latest && ./emsdk activate latest`). Expected: `emcc --version` prints a version, which goes in a comment in `build_demo.py`.
- [ ] **Step 2: Write `npu_matmul.c`:** one 16×16 int8 matmul done twice, by plain C loops and by the NPU, each timed with `nn_cycles()`. It prints both cycle counts with `nn_printf("%u")`, compares all 256 results and returns `0x600D` if equal, else `0xBAD`. It includes `32I/tests/npu/npu_isa.h` and `CRUDA/kernels/print.c` by relative path, so plain `emul 32I site/tools/programs/npu_matmul.c` works. Run that. Expected: `x10: 0x0000600d`.
- [ ] **Step 3: Write `check_demo.mjs`.** For each program and each of the five modes it runs native `run_test` and the same binary in `engine.js` under Node, and asserts equal cycles, all 32 registers, printed text, and empty errors. It also asserts `a0`: `fib` = `0x37`, `npu` and `vadd` = `0x600D`, `vit` = `0`; and that `vit` in scalar mode prints `done: 1735945 cycles in the model`. Run it. Expected: FAIL, `engine.js not found`.
- [ ] **Step 4: Write the wrapper.** It links `32I/src/*.cpp` except `main.cpp`, uses 64 MB of `Memory` and an attached `GridLauncher`, and runs the same stage order as `32I/tests/basic/main.cpp`. It captures `std::cout` and `std::cerr` by swapping their stream buffers, so no emulator file changes.
- [ ] **Step 5: Write `build_demo.py`.** Emulator: `emcc -O3 -sSINGLE_FILE=1 -sMODULARIZE=1 -sEXPORT_NAME=createEmulator -sENVIRONMENT=worker,node -sALLOW_MEMORY_GROWTH=1`. `fib`, `npu` and `vadd` use the exact compile line in `scripts/emul`. `vit` is **rebuilt from source** through `build()` in `run_vit.py`, with `BUILD_DIR` in a temp folder: the copy in `CRUDA/build/` is out of date (it gives 1,766,665). The script also runs the native emulator and writes `recorded.js`.
- [ ] **Step 6: Run `node site/tools/check_demo.mjs`.** Expected: `20/20 runs match the native emulator`.

### Task 3: Demo page

**Files:**
- Create: `site/demo.html`, `site/demo/demo.js`, `site/tools/package.json` (`puppeteer-core`), `site/tools/check_browser.mjs`

**Interfaces:**
- Consumes: the worker messages and page globals of Task 2.
- Produces: ids `program`, `mode`, `width`, `run`, `stop`, `output`, `cycles`, `a0`, `registers`, `source`, `history`, `local`; `document.body.dataset.run` = `idle | running | done | error`.
- Produces: `check_browser.mjs` with `test(name, async page => …)`, run once from `file://` with the network off and once from a local server under `/RISCV_CPU/`. Later tasks add tests here.

- [ ] **Step 1: Write the failing browser tests:**
  - `fib scalar`: `#a0` contains `0x00000037`, `#cycles` equals `RSVP_RECORDED.fib.scalar.cycles`.
  - `vadd at width 4`: `#a0` contains `0x0000600d`; cycles equal the recorded `w4`.
  - `history`: after those two runs `#history` has two rows.
  - `second run replaces the first`: start `vit`, then select `fib` and press Run; `#output` never contains `layernorm1` afterwards, and the result is fib's.
  - `stop`: start `vit`, press Stop; state is `idle` within 1 s and Run works again.
  - `no WebAssembly`: with `WebAssembly` deleted before load, the page shows an error and the recorded numbers, labelled `Recorded result`.
- [ ] **Step 2: Run `node site/tools/check_browser.mjs`.** Expected: every test FAILS.
- [ ] **Step 3: Write the page.** The worker comes from `new Blob([RSVP_ENGINE])`, with a new worker per run and the old one terminated. Program files load through added `<script>` tags, `vit.js` only when chosen. The width control is disabled in scalar mode. The cap is 50,000,000 cycles, and reaching it is reported as "stopped at the cycle limit".
- [ ] **Step 4: Write `#local`:** the `emul` and `assemblyinstruction -trace` command for each program (for `vit`: `run_vit.py`), plus why the C source is not editable.
- [ ] **Step 5: Decide on ViT.** Time it in Chrome three times. Keep it live if the slowest is under 10 s and `vit.js` is under 5 MB; otherwise it shows its recorded result, labelled as such, and the two tests that start `vit` use an endless-loop program instead. Report the time either way.
- [ ] **Step 6: Run `check_browser.mjs` and `check_site.py --only demo.html`.** Expected: all pass from both origins.

### Task 4: About page

**Files:** Create `site/about.html`, `site/assets/about.js`; modify `check_site.py`, `check_browser.mjs`, `facts.json`.

- [ ] **Step 1: Add** `REQUIRED["about.html"] = ["problem","idea","diagram","emulator","result","next"]` and a browser test: clicking or pressing Enter on each of the four diagram parts (`cpu`, `npu`, `gpu`, `memory`) shows that part's text. Run. Expected: FAIL.
- [ ] **Step 2: Write the page** in that order. The diagram is inline SVG. Without JavaScript, all four explanations are visible below it. `#result` uses `vit_results.md`: 3,244,418,578 cycles on the CPU alone, 1,735,945 with CRUDA, 1869.0×, with the lower-bound note beside it.
- [ ] **Step 3: Run both checks.** Expected: PASS. Then read the page as a newcomer and fix any term used before it is explained.

### Task 5: Architecture slide

**Files:** Create `site/architecture.html`; modify `check_site.py`, `check_browser.mjs`.

- [ ] **Step 1: Add** `REQUIRED["architecture.html"] = ["slide","fullscreen"]` and a browser test: at 1920×1080, 1024×768 and 390×844 nothing in `#slide` overflows it and the slide fits the window width; every block is a link; `f` and the button both enter full screen. Run. Expected: FAIL.
- [ ] **Step 2: Build the slide** from slide 6 of `temp/btp-deck-update.pptx`, at 16:9 with sizes in container units so it scales as one piece. No "NEW" badges, and the subtitle is `A C++ emulator of a RISC-V CPU, a matrix unit and a GPU, sharing one memory`. GPU block text: `4 SMs × 4 warps × 32 lanes` and `Workforce + GridLauncher`. Links: Models and CRUDA legos → `cruda.html`; C API and GPU → `code/gpu.html`; CPU → `code/cpu.html`; NPU → `code/npu.html`; Memory → `code/cpu.html#memory`; Verified against → `code/tests.html`.
- [ ] **Step 3: Run the checks** and compare a screenshot with the deck's slide. Expected: PASS, and the same look.

### Task 6: Code overview and CPU pages

**Files:** Create `site/code/index.html`, `site/code/cpu.html`; modify `check_site.py`, `facts.json`.

**Interfaces:** Produces the part-page order used in Tasks 6–9: what it is, how it works, where the code is, real excerpts, limits, how it is tested.

- [ ] **Step 1: Add** `REQUIRED` ids `["map","instruction","parts","vector"]` for `code/index.html` and `["what","state","stages","memory","code","limits","tested"]` for `code/cpu.html`. Run. Expected: FAIL.
- [ ] **Step 2: Write `code/index.html`:** folder map; one `addi` followed through fetch, decode, execute, read, writeback; links to the parts; `#vector` says what 32IV does today (configuration, loads, stores) and that arithmetic is not done.
- [ ] **Step 3: Write `code/cpu.html`** with excerpts from `32I/src/CPU.cpp`. `#memory` covers RAM, NPU registers at `0x80000000`, console at `0x90000000`, the host stack reserve and the lane stacks. It includes the halt rule, `rdcycle` and the opcode table (`0x0B`, `0x2B`, `0x5B`, `0x7B`).
- [ ] **Step 4: Run `check_site.py`** for both pages. Expected: PASS.

### Task 7: Superscalar page and window figure

**Files:** Create `site/code/superscalar.html`, `site/assets/window.js`, `site/tools/programs/window_example.c`, `site/tools/measured/superscalar.txt`; modify the checks and `facts.json`.

**Interfaces:** Produces `issueGroup(instrs, start, width) -> {count, reason}`, where each instruction is `{text, rd, uses: [regs], cls, jump, launch}` and `reason` is `"raw" | "port" | "jump" | "launch" | "width" | "end"`. It mirrors `CPU::hazard_scan()` (`32I/src/CPU.cpp:1158`).

- [ ] **Step 1: Write the failing tests.** Compile `window_example.c` (about 12 straight-line instructions that meet the RAW, store-port and jump rules) and trace it with `assemblyinstruction -trace -mode superscalar` at widths 1, 2, 4 and 10. Assert that stepping `issueGroup` gives the same groups as each trace. Expected: FAIL.
- [ ] **Step 2: Write `window.js` and the figure:** width selector, Next and Reset, the issued group highlighted, and one sentence naming the rule that stopped it. Without JavaScript, the width-4 result shows as a table.
- [ ] **Step 3: Re-measure the speedups.** The figures in `docs/superscalar-progress.md` predate the int8 NPU. Run the 256×256 matmul through `run_npu_tests.py` in scalar and at widths 2, 4 and 10, and save commands and output in `measured/superscalar.txt`. The page uses only these.
- [ ] **Step 4: Write the page:** ids `["what","window","figure","rules","predictor","results","code","limits","tested"]`. Run the checks. Expected: PASS.

### Task 8: NPU page

**Files:** Create `site/code/npu.html`; modify `check_site.py`, `facts.json`.

- [ ] **Step 1: Add** ids `["what","tile","instructions","output","tiling","code","limits","tested"]`. Run. Expected: FAIL.
- [ ] **Step 2: Write the page:** an SVG of A × B → C; a table of custom-0 funct3 0–6 from `32I/tests/npu/npu_isa.h`; the output stage `sat8(rshift(C, shift))` with one worked number; how a large matmul is cut into tiles; the one-cycle-per-instruction limit and what it leaves out.
- [ ] **Step 3: Run `check_site.py --only code/npu.html`.** Expected: PASS.

### Task 9: GPU page and Workforce figure

**Files:** Create `site/code/gpu.html`, `site/assets/workforce.js`, `site/tools/workforce_check.cpp`; modify the checks and `facts.json`.

**Interfaces:** Produces `planWork(n, numSms = 4, threadsPerSm = 128) -> {blockSize, numBlocks, blocks: [{first, count, sm}]}`. Rules from `32I/include/Workforce.h`; each block goes to the SM with the least work so far, lowest number on a tie, counting one unit per warp.

- [ ] **Step 1: Write the failing tests.** `workforce_check.cpp` links the real `Workforce.cpp` and prints the blocks for N = 1, 32, 33, 128, 129, 256, 1000 and 100000; `planWork` must agree. It also runs `vadd` and prints `GridLauncher::block_sm(k)`; `planWork(1000)` must give the same SMs. Browser test: blank, `0`, `-5`, `1.5` and `99999999999` each show a message and no blocks, and the page still answers N = 33. Expected: FAIL.
- [ ] **Step 2: Write `workforce.js` and the figure.** N is accepted from 1 to 1,000,000; above 64 blocks, the first 64 are drawn and the rest are counted.
- [ ] **Step 3: Write the page:** ids `["what","sm","divergence","launch","figure","faults","code","limits","tested"]`. SPLIT/JOIN is shown lane by lane. `#launch` covers LAUNCH (funct3 0) and LAUNCH.R (funct3 1). `#limits` covers no warp scheduler, no WSPAWN/BAR, warps of a block run one after another, kernels at `-O0` only.
- [ ] **Step 4: Run the checks.** Expected: PASS.

### Task 10: Tests page

**Files:** Create `site/code/tests.html`, `site/tools/measured/tests.txt`; modify `check_site.py`, `facts.json`.

- [ ] **Step 1: Run every suite** in the throwaway worktree and save each command with its closing lines in `measured/tests.txt`: `run_tests.py`, `run_opt_tests.py`, `run_arch_test.py`, `run_npu_tests.py`, `run_npu_tests.py --output-stage`, `make -C 32I run-simt-tests`, `run-cycle-tests`, `run-config-tests`, `CRUDA/run_nn_tests.py`, and `run_vit.py`. If one fails, stop and report it; the page never hides a failure.
- [ ] **Step 2: Add** ids `["approach","suites","run"]`. Run. Expected: FAIL.
- [ ] **Step 3: Write the page:** the idea (compare with something computed independently), then per suite what it checks, what it compares against, the command, and the result with its date. Run `check_site.py`. Expected: PASS.

### Task 11: CRUDA guide

**Files:** Create `site/cruda.html`, `site/tools/measured/cruda_commands.txt`; modify `check_site.py`, `facts.json`.

- [ ] **Step 1: Run every command the guide will show**, in order, in the throwaway worktree, saving the output in `measured/cruda_commands.txt`. The guide's results are copied from that file.
- [ ] **Step 2: Add** ids `["what","rules","setup","first-program","legos","own-kernel","model","testing"]`. Run. Expected: FAIL.
- [ ] **Step 3: Write the guide** as the spec's seven steps. Signatures are excerpts of `CRUDA/include/nn.h`. `#model` has the 12-step cycle table and a bar chart from `vit_results.md` (scalar host); follow the dataviz skill for the chart.
- [ ] **Step 4: Run `check_site.py --only cruda.html`.** Expected: PASS.

### Task 12: Timeline

**Files:** Create `site/timeline.html`; modify `check_site.py`.

- [ ] **Step 1: Add `check_timeline`:** each entry is `<li data-commit="44b0644"><time datetime="2026-08-30">`; the commit must exist and its date must match `git log`. Ids: `["timeline","dates-note"]`. Run. Expected: FAIL.
- [ ] **Step 2: Write the ten entries** from the spec's table, each with what, why, one number or test, and a commit link. `#dates-note` says these are commit dates, so work can be older than its entry.
- [ ] **Step 3: Run `check_site.py`** with no `--only`. Expected: PASS for all 12 pages.

### Task 13: Final pass and publishing

**Files:** Create `site/tools/publish.sh`, `site/tools/README.md`.

**Interfaces:** Produces `publish.sh [--push]`. Without `--push` it only assembles the branch contents (`site/` minus `tools/`, plus `.nojekyll`) in a temp folder and prints its path.

- [ ] **Step 1: Run every check against the assembled folder.** Expected: all pass, no `tools/` inside, total size printed.
- [ ] **Step 2: Screenshot all 12 pages** at 390, 1366 and 1920 px wide, look at each one, and fix what is wrong.
- [ ] **Step 3: Edit the prose** of every page with the humanizer skill, then rerun `check_site.py`.
- [ ] **Step 4: Show the user the site locally and ask before pushing.** Only then run `publish.sh --push`, which pushes to `gh-pages` and touches no other branch.
- [ ] **Step 5: After the user turns Pages on,** run the browser tests against `https://vroopaaa.github.io/RISCV_CPU/`. Expected: PASS.

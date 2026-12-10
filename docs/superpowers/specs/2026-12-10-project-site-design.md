# RSVP project site: design

Date: 2026-12-10. Status: waiting for review.

## Goal

A small public website that explains RSVP to anyone: someone who has never heard of it,
someone who wants the code in detail, and an audience watching a presentation. It must
make sense without a presenter, and it must be good enough to present from.

It is done when:

- a newcomer can say what RSVP is after reading one page;
- a developer can find the file and function behind each part, and write and run a first
  CRUDA program by following the guide;
- the whole architecture can be shown on one full-screen slide;
- the real emulator runs in the browser, live, during a presentation.

## Rules

- **No people's names anywhere**: pages, footers, timeline, page metadata, code excerpts. The
  repo link is the only place the GitHub username appears.
- **Hosted only on this repo's GitHub Pages.** No other host.
- **Plain HTML, CSS and JavaScript.** No framework, no site generator, nothing loaded from
  another server (fonts are stored in the site).
- **Opens from disk too.** Double-clicking `site/index.html` works with no internet, demo
  included, so a presentation does not depend on the network.
- **Every number has a source in the repo**, or comes from a command run while building the
  site. Where the BTP deck and the repo disagree, the repo wins.
- **Say what is not finished**: 32IV vector arithmetic, WSPAWN/BAR and the warp scheduler, and
  that NPU cycles are lower bounds (1 cycle per instruction, no DRAM cost).
- The emulator's own source (`32I/`, `32IV/`, `CRUDA/`) is not changed.

## Pages

Every page has the same top menu and ends with links to sensible next pages.

| File | Opened by | Contents |
|---|---|---|
| `index.html` | – | One-sentence description, then "What do you want to know?" with six choices. |
| `about.html` | What is this project? | Plain-word explanation, see below. |
| `architecture.html` | Show me the whole architecture | One full-screen slide, see below. |
| `code/index.html` | I want the codebase in detail | Folder map, the life of one instruction, links to the part pages. |
| `code/cpu.html` | code | State, five stages, decode, memory map, console, `rdcycle`, halt rule. |
| `code/superscalar.html` | code | Window, hazard scan, memory classes, branch predictor, measured speedups. |
| `code/npu.html` | code | 16×16 int8 tile, custom-0 instructions, output stage, tiling a big matmul. |
| `code/gpu.html` | code | SM / warp / lane, register file, SPLIT/JOIN, LAUNCH, Work launch and the Workforce, faults. |
| `code/tests.html` | code | Every test suite: what it checks, what it compares against, command, latest result. |
| `cruda.html` | I want to use CRUDA | How-to guide, see below. |
| `demo.html` | Let me try it | Live emulator, see below. |
| `timeline.html` | How did it get here? | Timeline, see below. |

The vector extension (32IV) gets a short "in progress" section on `code/index.html`, not a page.

### about.html

Assumes nothing beyond "a computer runs programs". In order: the problem (a neural network is
mostly multiplying large matrices, and a plain CPU does that one step at a time); the idea (keep
a small CPU in charge and put two helpers beside it); a diagram of CPU, NPU, GPU and memory
where clicking a part explains it in two or three sentences; what "emulator" means and why build
one before hardware; the result on one ViT block; where to go next. Each new term is explained
where it first appears.

### architecture.html

Slide 6 of `temp/btp-deck-update.pptx` ("RSVP today: the whole system") rebuilt in HTML at 16:9,
with a full-screen button. Every block links to its detail page. Changes from the original:

- The Workforce launcher is shown as finished (commit `8c548b6`), and the subtitle that says it
  is in progress is replaced.
- The "NEW" badges go: they mean "since week 39", which a visitor cannot know.

### Part pages (`code/*.html`)

Same order on each: what it is, how it works with a diagram, the files and functions that do it,
short real excerpts with a link to the file on GitHub, limits, how it is tested. One small
interactive figure each on the two pages where movement explains more than text:

- `superscalar.html`: step through a window of instructions and see which ones issue together
  and which rule stopped the rest.
- `gpu.html`: enter a number of items N and see the blocks the Workforce makes and the SM each
  one goes to, using the formulas in `32I/include/Workforce.h`.

### cruda.html

1. What CRUDA is, and its shared rules (int8 tensors, 16×16 tiles, `ldt`, requantize).
2. Setup: the tools needed and how to check them.
3. First program: `CRUDA/tests/vadd.c` line by line, the command to run it, the expected output.
4. The legos: for each, what it computes, its C signature, NPU or GPU, and a short example.
5. Writing your own GPU kernel: `simt_run`, `simt_item_idx`, the SPLIT/JOIN pattern, and why
   kernels must be compiled at `-O0`.
6. A full model: the 12 steps of `vit.c` with cycles per step against the CPU-only baseline.
7. Testing a lego with `run_nn_tests.py`.

### timeline.html

One entry per milestone: date, what was built, why it mattered, the key number or test, a link to
the commit. Dates are commit dates, and the page says so.

| Date (2026) | Milestone |
|---|---|
| 26–31 Jul | First commit, first ADDI executed, multiply/divide added |
| 2 Aug | Python test suite: native result against emulator result |
| 6–11 Aug | Vector extension started; official riscv-arch-test files; -O0 to -O3 sweep |
| 30 Aug | NPU |
| 7–8 Sep | Superscalar mode, then dynamic branch prediction |
| 5 Oct | NPU inputs become int8 |
| 6–7 Oct | SIMT GPU, the LAUNCH instruction, C API for kernels |
| 21 Oct | NPU output stage, first CRUDA lego (`gemm`) |
| 10 Nov | CRUDA GPU legos and the full ViT block |
| 10 Dec | Work launch (Workforce), console printing, ViT report |

Reasons and dead ends come from `docs/superscalar-progress.md` and `docs/CUDA/progress.md`.

## Demo

The real C++ emulator (`32I/src/` without `main.cpp`) plus a thin wrapper, compiled to
WebAssembly with Emscripten. It is the same code as `run_test`, not a JavaScript imitation.

- **Programs**, precompiled with the repo's own flags and linker scripts: Fibonacci, a 16×16 NPU
  matmul, `vadd.c` on the GPU. The ViT block is added only if it runs in under 10 seconds in
  Chrome on this laptop and its file is under 5 MB; otherwise the page shows recorded results and
  says they are recorded.
- **Controls:** program, scalar or superscalar, issue width 1–10, Run.
- **Output:** what the program printed, cycle count, `a0` with the expected value, all 32
  registers, and the program's C source beside it. Earlier runs stay in a small table so widths
  can be compared.
- The page says that the C source is not editable, because GCC cannot run on a static page.
- It runs in a background worker so the page never freezes, with a cycle cap and a Stop button.
- If WebAssembly is unavailable or a run fails, the page shows the error and recorded results.
- Below it: the `emul` and `assemblyinstruction -trace` commands that give the same results
  locally.

## Look

Follows the BTP deck: navy text and panels, light blue-grey cards, blue for the NPU, teal for the
GPU, amber for highlights, serif headings and a sans-serif body. Readable on a phone and on a
projector. Keyboard usable, and animations are off when the system asks for reduced motion.

## Files

```
site/
  index.html about.html architecture.html cruda.html demo.html timeline.html
  code/       index, cpu, superscalar, npu, gpu, tests
  assets/     site.css, site.js, fonts/
  demo/       emulator (JS with the WebAssembly inside) and program files
  tools/      emulator wrapper, build script, check script (not published)
```

Built demo files are kept in the repo, so editing the text never needs Emscripten. Emscripten is
installed outside the repo.

## Publishing

The contents of `site/`, without `tools/`, go to a `gh-pages` branch that holds only the site.
The address is `https://vroopaaa.github.io/RISCV_CPU/`. Pushing happens only after an explicit go-ahead.
After the first push, Pages is switched on once by hand: repo Settings → Pages → Deploy from a
branch → `gh-pages`, `/ (root)`.

A separate branch is used because the repo already has a `docs/` folder of working notes, which
Pages would otherwise publish with the site.

## Checks before review

1. **Demo against the native emulator:** every demo program, scalar and superscalar widths 1, 2,
   4 and 10. Registers, cycles and printed text must match `run_test` exactly.
2. **Links:** every internal link and anchor resolves, from disk and under `/RISCV_CPU/`.
3. **Names:** a search of the published files finds no people's names.
4. **Numbers:** each figure on the site is listed with its source file and checked against it. Test
   results come from running the suites, not from older documents.
5. **Commands:** every command in the CRUDA guide is run exactly as written.
6. **Layout:** screenshots of every page at phone, laptop and projector size are looked at.

## Not included

Editing or compiling C in the browser, search, comments, analytics, translations, a custom domain,
and any change to the emulator or CRUDA themselves.

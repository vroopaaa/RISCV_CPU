# ViT block on RSVP: baseline vs CRUDA

One Sparse-ViT-Det ViT block (8 batches × 32 tokens, width 384, 6 heads, MLP width 1536,
int8) written twice: `vit_baseline.c` runs everything on the host CPU, and `vit.c` runs the
same integer arithmetic on CRUDA (NPU for matrix multiplies, 4-SM GPU for everything else).
The GPU steps are launched as Work (`LAUNCH.R`, `simt_run`): the program gives only the
number of items and the hardware picks the blocks. The outputs of the two programs match
bit for bit in every mode. All numbers are emulated cycles.

![ViT block](vit_block.png)

## Summary

| Host CPU | Baseline (cycles) | CRUDA (cycles) | Speedup | CRUDA NPU steps | CRUDA GPU steps | GPU share of CRUDA |
|---|---:|---:|---:|---:|---:|---:|
| scalar | 3,244,418,578 | 1,735,945 | 1869.0× | 867,124 | 868,821 | 50.0% |
| superscalar, width 2 | 1,855,992,924 | 1,303,630 | 1423.7× | 435,128 | 868,502 | 66.6% |
| superscalar, width 4 | 938,159,264 | 1,119,536 | 838.0× | 251,109 | 868,427 | 77.6% |
| superscalar, width 10 | 938,009,286 | 1,010,180 | 928.6× | 141,773 | 868,407 | 86.0% |

## Per step, every host mode

Each cell is CRUDA's cycles for that step, with its speedup over the baseline in the same
host mode in brackets.

| # | Step | Runs on | scalar | width 2 | width 4 | width 10 |
|---:|---|---|---:|---:|---:|---:|
| 1 | LayerNorm 1 | GPU | 148,372 (18.1×) | 148,325 (11.2×) | 148,314 (9.7×) | 148,312 (9.7×) |
| 2 | QKV projection | NPU | 213,167 (3738.2×) | 106,706 (4267.3×) | 61,534 (3714.3×) | 34,962 (6537.3×) |
| 3 | Scores | NPU | 14,742 (1751.2×) | 7,886 (2045.2×) | 4,842 (2670.8×) | 3,795 (3407.6×) |
| 4 | Softmax | GPU | 69,279 (18.0×) | 69,240 (12.9×) | 69,231 (10.8×) | 69,230 (10.1×) |
| 5 | Weighted sum (P·V) | NPU | 19,228 (1217.2×) | 10,291 (1299.6×) | 6,325 (1104.3×) | 5,412 (1290.5×) |
| 6 | Output projection | NPU | 71,135 (3734.0×) | 35,614 (4261.9×) | 20,540 (3709.2×) | 11,677 (6524.5×) |
| 7 | Residual 1 | GPU | 123,858 (7.9×) | 123,784 (4.8×) | 123,767 (4.0×) | 123,760 (3.2×) |
| 8 | LayerNorm 2 | GPU | 148,373 (18.1×) | 148,325 (11.2×) | 148,314 (9.7×) | 148,312 (9.7×) |
| 9 | MLP layer 1 (FC1) | NPU | 284,182 (3738.7×) | 142,248 (4268.1×) | 82,030 (3715.0×) | 46,600 (6539.6×) |
| 10 | GELU | GPU | 255,084 (10.8×) | 255,045 (6.2×) | 255,035 (4.6×) | 255,034 (4.6×) |
| 11 | MLP layer 2 (FC2) | NPU | 264,670 (3998.7×) | 132,383 (4568.3×) | 75,838 (3991.1×) | 39,327 (7696.5×) |
| 12 | Residual 2 | GPU | 123,855 (12.7×) | 123,783 (8.7×) | 123,766 (6.4×) | 123,759 (6.4×) |
| | **CRUDA model** | | **1,735,945 (1869.0×)** | **1,303,630 (1423.7×)** | **1,119,536 (838.0×)** | **1,010,180 (928.6×)** |
| | Baseline model, for reference | host CPU | 3,244,418,578 | 1,855,992,924 | 938,159,264 | 938,009,286 |

## Per step, scalar host

| # | Step | Runs on | Baseline | CRUDA | Speedup |
|---:|---|---|---:|---:|---:|
| 1 | LayerNorm 1 | GPU | 2,680,093 | 148,372 | 18.1× |
| 2 | QKV projection | NPU | 796,853,382 | 213,167 | 3738.2× |
| 3 | Scores | NPU | 25,816,062 | 14,742 | 1751.2× |
| 4 | Softmax | GPU | 1,244,194 | 69,279 | 18.0× |
| 5 | Weighted sum (P·V) | NPU | 23,404,430 | 19,228 | 1217.2× |
| 6 | Output projection | NPU | 265,618,989 | 71,135 | 3734.0× |
| 7 | Residual 1 | GPU | 983,063 | 123,858 | 7.9× |
| 8 | LayerNorm 2 | GPU | 2,680,040 | 148,373 | 18.1× |
| 9 | MLP layer 1 (FC1) | NPU | 1,062,470,478 | 284,182 | 3738.7× |
| 10 | GELU | GPU | 2,752,533 | 255,084 | 10.8× |
| 11 | MLP layer 2 (FC2) | NPU | 1,058,342,427 | 264,670 | 3998.7× |
| 12 | Residual 2 | GPU | 1,572,887 | 123,855 | 12.7× |
| | **Model (steps 1–12)** | | **3,244,418,578** | **1,735,945** | **1869.0×** |
| | Whole program | | 3,244,438,101 | 1,754,229 | 1849.5× |

## Per step, superscalar, width 2

| # | Step | Runs on | Baseline | CRUDA | Speedup |
|---:|---|---|---:|---:|---:|
| 1 | LayerNorm 1 | GPU | 1,665,438 | 148,325 | 11.2× |
| 2 | QKV projection | NPU | 455,344,784 | 106,706 | 4267.3× |
| 3 | Scores | NPU | 16,128,283 | 7,886 | 2045.2× |
| 4 | Softmax | GPU | 895,594 | 69,240 | 12.9× |
| 5 | Weighted sum (P·V) | NPU | 13,374,156 | 10,291 | 1299.6× |
| 6 | Output projection | NPU | 151,782,171 | 35,614 | 4261.9× |
| 7 | Residual 1 | GPU | 589,840 | 123,784 | 4.8× |
| 8 | LayerNorm 2 | GPU | 1,665,370 | 148,325 | 11.2× |
| 9 | MLP layer 1 (FC1) | NPU | 607,126,054 | 142,248 | 4268.1× |
| 10 | GELU | GPU | 1,572,878 | 255,045 | 6.2× |
| 11 | MLP layer 2 (FC2) | NPU | 604,766,997 | 132,383 | 4568.3× |
| 12 | Residual 2 | GPU | 1,081,359 | 123,783 | 8.7× |
| | **Model (steps 1–12)** | | **1,855,992,924** | **1,303,630** | **1423.7×** |
| | Whole program | | 1,856,004,107 | 1,314,389 | 1412.1× |

## Per step, superscalar, width 4

| # | Step | Runs on | Baseline | CRUDA | Speedup |
|---:|---|---|---:|---:|---:|
| 1 | LayerNorm 1 | GPU | 1,434,560 | 148,314 | 9.7× |
| 2 | QKV projection | NPU | 228,557,732 | 61,534 | 3714.3× |
| 3 | Scores | NPU | 12,931,825 | 4,842 | 2670.8× |
| 4 | Softmax | GPU | 750,279 | 69,231 | 10.8× |
| 5 | Weighted sum (P·V) | NPU | 6,984,388 | 6,325 | 1104.3× |
| 6 | Output projection | NPU | 76,186,387 | 20,540 | 3709.2× |
| 7 | Residual 1 | GPU | 491,531 | 123,767 | 4.0× |
| 8 | LayerNorm 2 | GPU | 1,434,257 | 148,314 | 9.7× |
| 9 | MLP layer 1 (FC1) | NPU | 304,743,394 | 82,030 | 3715.0× |
| 10 | GELU | GPU | 1,179,660 | 255,035 | 4.6× |
| 11 | MLP layer 2 (FC2) | NPU | 302,678,805 | 75,838 | 3991.1× |
| 12 | Residual 2 | GPU | 786,446 | 123,766 | 6.4× |
| | **Model (steps 1–12)** | | **938,159,264** | **1,119,536** | **838.0×** |
| | Whole program | | 938,167,493 | 1,127,577 | 832.0× |

## Per step, superscalar, width 10

| # | Step | Runs on | Baseline | CRUDA | Speedup |
|---:|---|---|---:|---:|---:|
| 1 | LayerNorm 1 | GPU | 1,432,474 | 148,312 | 9.7× |
| 2 | QKV projection | NPU | 228,557,730 | 34,962 | 6537.3× |
| 3 | Scores | NPU | 12,931,823 | 3,795 | 3407.6× |
| 4 | Softmax | GPU | 702,647 | 69,230 | 10.1× |
| 5 | Weighted sum (P·V) | NPU | 6,984,380 | 5,412 | 1290.5× |
| 6 | Output projection | NPU | 76,186,385 | 11,677 | 6524.5× |
| 7 | Residual 1 | GPU | 393,228 | 123,760 | 3.2× |
| 8 | LayerNorm 2 | GPU | 1,432,319 | 148,312 | 9.7× |
| 9 | MLP layer 1 (FC1) | NPU | 304,743,392 | 46,600 | 6539.6× |
| 10 | GELU | GPU | 1,179,660 | 255,034 | 4.6× |
| 11 | MLP layer 2 (FC2) | NPU | 302,678,803 | 39,327 | 7696.5× |
| 12 | Residual 2 | GPU | 786,445 | 123,759 | 6.4× |
| | **Model (steps 1–12)** | | **938,009,286** | **1,010,180** | **928.6×** |
| | Whole program | | 938,016,767 | 1,017,592 | 921.8× |

## Before / after: GPU legos moved to Work launches

Before, every GPU lego chose its own launch shape (`simt_launch` with 128-thread blocks, or
32-thread blocks for the row-wise legos), and every lane checked `if (simt_split(i < count))`
because the last block could be partly unused. Now each lego calls `simt_run(kernel, N, &args)`
with N = elements or rows; the Workforce sizes the blocks so no lane past N exists, and
the lane reads its item with `simt_item_idx()`. CRUDA cycles, scalar host:

| # | Step | Runs on | Before | After | Change |
|---:|---|---|---:|---:|---:|
| 1 | LayerNorm 1 | GPU | 148,468 | 148,372 | -0.1% |
| 2 | QKV projection | NPU | 213,167 | 213,167 | 0 |
| 3 | Scores | NPU | 14,742 | 14,742 | 0 |
| 4 | Softmax | GPU | 69,655 | 69,279 | -0.5% |
| 5 | Weighted sum (P·V) | NPU | 19,228 | 19,228 | 0 |
| 6 | Output projection | NPU | 71,135 | 71,135 | 0 |
| 7 | Residual 1 | GPU | 146,173 | 123,858 | -15.3% |
| 8 | LayerNorm 2 | GPU | 148,469 | 148,373 | -0.1% |
| 9 | MLP layer 1 (FC1) | NPU | 284,182 | 284,182 | 0 |
| 10 | GELU | GPU | 344,214 | 255,084 | -25.9% |
| 11 | MLP layer 2 (FC2) | NPU | 264,670 | 264,670 | 0 |
| 12 | Residual 2 | GPU | 146,170 | 123,855 | -15.3% |
| | **CRUDA model** | | **1,870,273** | **1,735,945** | **-7.2%** |

GPU steps and model, every host mode:

| Host CPU | GPU steps before | GPU steps after | Change | Model before | Model after | Change |
|---|---:|---:|---:|---:|---:|---:|
| scalar | 1,003,149 | 868,821 | -13.4% | 1,870,273 | 1,735,945 | -7.2% |
| superscalar, width 2 | 1,002,747 | 868,502 | -13.4% | 1,437,872 | 1,303,630 | -9.3% |
| superscalar, width 4 | 1,002,645 | 868,427 | -13.4% | 1,253,807 | 1,119,536 | -10.7% |
| superscalar, width 10 | 1,002,625 | 868,407 | -13.4% | 1,144,409 | 1,010,180 | -11.7% |

- **GELU and the residual adds gain the most** (GELU −25.9%, residuals −15.3%). They do one
  element per lane, so the dropped per-lane work (the `count` load, the compare, SPLIT and
  JOIN, adding `base`) was a large part of each lane's few instructions.
- **LayerNorm and softmax barely change** (−0.1% and −0.5%). They do one row per lane and
  loop over 384 columns, so the same saving is spread over a long loop.
- **The block shapes the Workforce picks spread the work exactly as the hand-chosen ones did.**
  For example LayerNorm's 256 rows were 8 blocks of 32 (2 one-warp blocks per SM) and are now
  4 blocks of 64 (one two-warp block per SM): 2 warps per SM either way.
- **No GPU step got slower.** A few NPU steps changed by 1–35 cycles in the superscalar modes
  (largest: P·V at width 10, 5,377 → 5,412) and none changed with a scalar host. The NPU steps
  don't use the GPU; the kernel files got shorter, so the host code moved to other addresses,
  which changes how the superscalar fetch windows and branch predictor line up with it.
- **The output is unchanged:** it matches `vit_baseline.c` bit for bit, as before.

## Same binary on different GPUs

`vit.c` built once and run (scalar host) on emulators built with a different number of SMs
and warps per SM (`-DGPU_NUM_SMS`, `-DSIMT_WARPS_RESIDENT`). `vit_out` and the printed
text (apart from the cycle numbers) are identical on every config; only the time changes.

| # | Step | Runs on | 1 SM × 2 warps | 2 SM × 4 warps | 4 SM × 4 warps | 8 SM × 8 warps |
|---:|---|---|---:|---:|---:|---:|
| 1 | LayerNorm 1 | GPU | 593,116 | 296,620 | 148,372 | 74,248 |
| 2 | QKV projection | NPU | 213,167 | 213,167 | 213,167 | 213,167 |
| 3 | Scores | NPU | 14,742 | 14,742 | 14,742 | 14,742 |
| 4 | Softmax | GPU | 276,783 | 138,447 | 69,279 | 34,695 |
| 5 | Weighted sum (P·V) | NPU | 19,228 | 19,228 | 19,228 | 19,228 |
| 6 | Output projection | NPU | 71,135 | 71,135 | 71,135 | 71,135 |
| 7 | Residual 1 | GPU | 494,802 | 247,506 | 123,858 | 62,034 |
| 8 | LayerNorm 2 | GPU | 593,117 | 296,621 | 148,373 | 74,249 |
| 9 | MLP layer 1 (FC1) | NPU | 284,182 | 284,182 | 284,182 | 284,182 |
| 10 | GELU | GPU | 1,020,012 | 510,060 | 255,084 | 127,596 |
| 11 | MLP layer 2 (FC2) | NPU | 264,670 | 264,670 | 264,670 | 264,670 |
| 12 | Residual 2 | GPU | 494,799 | 247,503 | 123,855 | 62,031 |
| | **CRUDA model** | | **4,339,753** | **2,603,881** | **1,735,945** | **1,301,977** |
| | GPU steps | | 3,472,629 | 1,736,757 | 868,821 | 434,853 |

- **The GPU steps scale with the number of SMs:** 1 → 2 → 4 → 8 SMs gives 3,472,629 →
  1,736,757 → 868,821 → 434,853 GPU cycles, about half each time. The warps per SM barely
  matter: an SM runs its warps one after another in this model, so it is the number of SMs
  that sets the time (the config test shows the same: 1,000 items take 640 device cycles on
  one SM with 2, 4 or 8 warps).
- **The NPU steps don't change at all**: they don't use the GPU.

## Observations

- **The matrix multiplies gain the most.** The six NPU steps run 1,100–7,700× faster than
  on the host CPU. In the baseline they are almost all of the time: QKV, output
  projection, FC1 and FC2 together take 98.1% of the scalar baseline's cycles (99.6%
  with scores and P·V).
- **The GPU steps gain 3–18×, and dominate CRUDA's time at wider hosts.** They cost about
  0.87M cycles in every mode: 50% of CRUDA's total with a scalar host, 86% at width 10. GELU
  (255,034 cycles) is the largest single step at width 10; with a scalar host FC1 is.
- **A wider host speeds up the NPU steps but not the GPU steps.** The host CPU issues
  the NPU instructions, so CRUDA's NPU cycles fall from 867k (scalar) to 141k (width 10).
  A GPU step is a launch whose cycles are counted on the GPU, so the host's width does
  not change them.
- **The baseline stops improving at width 4.** Width 4 and width 10 give almost the same
  cycle counts (938.2M and 938.0M).
- **Caveat:** the NPU is modelled at 1 cycle per instruction, so its cycle counts are
  lower bounds.

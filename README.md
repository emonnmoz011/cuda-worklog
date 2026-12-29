# CUDA Worklog

Kernel-by-kernel practice. Every kernel written from scratch, measured, and profiled.

## Hardware — lab machine (RTX 3050)

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 OEM |
| Compute capability | 8.6 (`-arch=sm_86`) |
| Global memory | 8 GB |
| SMs | 18 |
| Max threads / SM | 1536 (48 warps) |
| Shared memory / block | 48 KB |
| Memory clock | 7001 MHz |
| Memory bus | 128-bit |
| **Peak memory bandwidth** | **224 GB/s** |

## Hardware — personal PC (RTX 5070, WSL2)

| | |
|---|---|
| Compute capability | 12.0 (`-arch=sm_120`) |
| Memory | 12 GB |
| SMs | 48 |
| Max warps / SM | 48 |
| DRAM frequency | 13.99 GHz |
| **Peak memory bandwidth** | **671 GB/s** |

## Results — RTX 5070

| Kernel | GB/s | % of peak | Notes |
|---|---|---|---|
| vector add | 592.5 | 88.3 | both accesses coalesced |
| SAXPY | 585.3 | 87.2 | same bytes as vector add, confirms the harness |
| array reverse | 584.0 | 87.0 | reversed writes stay inside the same chunk |
| stencil naive | 581.8 | 86.7 | 7 reads per element, L1 absorbs the repeats |
| stencil shared | 574.5 | 85.6 | slightly slower, cache already did the job |
| scatter (stride 8) | 111.2 | 16.6 | 5.3x slower, each thread in its own chunk |
| transpose naive | 220.9 | 32.9 | read coalesced, write scattered |
| transpose shared | 318.0 | 47.4 | shared memory makes both global accesses coalesced |
| transpose padded | 419.7 | 62.5 | tile[32][33] removes bank conflicts, +32% |

## What the numbers taught

**Coalescing dominates.** Stride 8 cost 5.3x. Nothing else came close to
that penalty.

**Shared memory is not always a win.** It lost on the stencil, where L1
already handled the reuse. It won big on the transpose, where the problem
was a scattered write pattern no cache can fix.

**Bank conflicts are cheap to fix.** One character, `tile[32][33]` instead
of `tile[32][32]`, gave 32%.

## Block size sweep — vector add, N = 100M

| Threads | GB/s | % of peak |
|---|---|---|
| 64 | 593.9 | 88.5 |
| 128 | 590.4 | 88.0 |
| 256 | 592.5 | 88.3 |
| 512 | 592.8 | 88.3 |
| 1024 | 562.8 | 83.9 |

Block size has almost no effect here. 64 through 512 sit within 0.6% of
each other. Only 1024 loses speed: one block is 32 warps and the SM allows
48, so just one block fits and a third of the warp slots sit empty.

For a memory-bound kernel the pipe is already near full, so regrouping
threads does not help.

## GEMM ladder — RTX 5070, N = 2048

Baseline for all rungs: cuBLAS, about 21,400 to 23,950 GFLOPS depending on the day.
Theoretical FP32 peak is 37,990 GFLOPS (48 SMs x 128 cores x 2 x 3.09 GHz),
so cuBLAS itself reaches 56% to 63% of peak.

| Rung | GFLOPS | % of cuBLAS | Change |
|---|---|---|---|
| naive | 1,983 | 8.3 | baseline. Each output element reads a full row of A and a full column of B from global memory, so every element is fetched 2048 times. |
| shared tiling | 2,713 | 11.4 | +37% over naive. Tiles of A and B loaded once per block into shared memory, reused by all 1024 threads. |
| 1D block tiling | 5,963 | 25.0 | +120%. Each thread computes 8 outputs in one column instead of 1, so one sB value is loaded and reused 8 times. 9 shared loads per 8 multiply-adds instead of 2 per 1. |
| 2D block tiling | 11,379 | 48.3 | +91%. Each thread computes an 8x8 block of C instead of a column of 8. 16 shared loads feed 64 multiply-adds, 0.25 loads per math. |
| vectorized loads + transposed sA | 14,390 | 60.2 | +26%. float4 loads for the global tile fetches, and sA stored transposed as [BK][BM] so the 8 avals per thread sit contiguous in shared memory. The transpose is where the gain came from — vectorizing the global loads alone was worth ~1%. |
| + float4 shared reads (commit `a2a6b75`) | 15,569 | 65.7 | +9%. TM=TN=8. avals and bvals read as two float4 each instead of 8 scalar loads. Shared-load passes did not change (83.9M before, 84.1M after), so the gain did not come from fewer passes. |
| regrouped sB layout (`gemm_tn8.cu`) | 14,495 | 60.5 | No gain. Shared-load passes fell 40% (84.0M to 50.5M), but the same kernel without regrouping ran at 14,482. Both drop a leftover scalar loop that the row above still has. That row is faster, reason not known yet. |
| wider block, TN=16 (`gemm.cu`) | 9,331 | 43.6 | Slower than TN=8. BM=128, BN=256, TM=8, TN=16. Uses 163 registers instead of 91, so only 1 block fits per SM instead of 2. |
| TN=16 + double buffering (`gemm_db.cu`) | 10,755 | 50.2 | +15% over the TN=16 row, measured in alternating runs. The next tile is loaded while the current one is computed. 179 registers, still 1 block per SM. |
| TN=16 + double buffering + `__launch_bounds__(256,2)` | 1,617 | 6.8 | -87%. Forcing 2 blocks per SM capped registers at 128 and caused 320 B of spills. |
| **TN=8 + double buffering (`gemm_tn8_db.cu`)** | **16,394** | **76.6** | Best so far. +25% over `gemm_tn8.cu` in alternating runs. 123 registers, so 2 blocks still fit per SM. All 4,194,304 cells of C match cuBLAS. |

**Correction (Dec 2026):** an earlier version of this table listed the TN=16 kernel at 17,156 GFLOPS (80.4%). That was wrong. The kernel had an indexing bug, and the check did not catch it because it was reading cuBLAS's output instead of mine. Both are fixed. The rows before "float4 shared reads" and the `__launch_bounds__` row have not been re-checked with the fixed check yet.

cuBLAS itself ran between about 21,400 and 23,950 GFLOPS on different days, so compare the % of cuBLAS column, not GFLOPS.

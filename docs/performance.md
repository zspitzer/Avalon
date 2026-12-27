# Performance

All numbers on this page were measured on consumer hardware, not a flagship machine. Unless stated otherwise they use
the Avalon GGUF files, greedy decoding, and the settings of the command in [getting-started.md](getting-started.md#run-by-hand).

Reference machine:

| part | what we have | why it matters |
|---|---|---|
| CPU | **AMD Ryzen 7 3800XT** (Zen 2, Ryzen 3000 family, 2019), 8 cores | computes the experts that are not on the GPU |
| RAM | **DDR4-3200, dual channel** (33 - 35 GB/s measured), 64 GB (16 GB works) | every expert missing from the GPU is read from here |
| GPU | **AMD Radeon RX 7900 XT 20 GB** (RDNA3, 2022), **ROCm**, no NVIDIA, no CUDA | holds the dense weights, the KV cache and a cache of the hottest experts |
| bus | **PCIe 3.0 x16** (~14 GB/s), on a B450 board | every expert copied to the GPU goes through it |

The model is ~89 GiB; the GPU holds ~4.6 GiB of dense weights plus a cache of 9 - 14 GiB of experts, the rest stays in
RAM, and with less RAM than the experts take (~49 GiB) Avalon reads the missing ones from the disk itself. The disk
here is an NVMe SSD, a Kingston FURY Renegade (PCIe 4.0) running at PCIe 3.0, ~3.7 GB/s; a SATA SSD was not measured,
and with less RAM the speed depends on it. Numbers with less RAM are in [ram-cache.md](ram-cache.md).

## Qwen3.8-Flash-Next

[IQ3_KS hybrid](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF) (2 - 4-bit experts, perplexity close
to Unsloth's UD-IQ4_XS), greedy decoding, 512 tokens, MTP speculative decoding with 2 draft tokens; best case: mean of 3
answers, the other rows: median of 2 runs (Nov 1, ROCm 7.2.4):

| case | generation, no MTP | generation, MTP | prefill, no MTP / MTP |
|---|---|---|---|
| 32k context, short prompt, warm cache | 66.1 t/s | **98.4 t/s** | - |
| 32k context, 32k filled | 62.3 t/s | 88.0 t/s | 1,854 / 1,680 t/s |
| 256k context, 131k filled | 60.5 t/s | 88.0 t/s | 1,693 / 1,521 t/s |
| 256k context, 250k filled | 57.3 t/s | 81.1 t/s | 1,491 / 1,342 t/s |

Missed experts that every token of a verification routes only at rank 7 or lower are skipped, as Strata does on CUDA
and RDNA4 (its route tail skip is off by default on RDNA3). On by default for Qwen3.8, off for Qwen4-35B-A3B;
`GGML_CUDA_MOE_TAIL_SKIP=0` turns it off, `=7` on. Without it: 62.8 / 90.7 t/s on a short prompt, 51.2 / 71.0 t/s at
250k filled, prefill within 3%. GSM8K is the same with and without (see [quality.md](quality.md)).

The full 256k context fits with the MTP draft model, the KV cache in q8_0 / q4_0 and the expert cache, under 19.7 GiB
of VRAM.

## Same machine, Strata

With MTP, Avalon generates **44% faster than Strata** on a short prompt and 30% faster at 250k filled:

| engine | short prompt, no MTP / MTP | 256k context, 250k filled, no MTP / MTP | max prefill |
|---|---|---|---|
| **Avalon** | **66.1 / 98.4 t/s** | **57.3 / 81.1 t/s** | **1,854 t/s** |
| [Strata](https://github.com/Niko1221/Strata) v0.2.9 (HIP) | 51.1 / 68.4 t/s | 48.3 / 62.6 t/s | 1,453 t/s |

Same day, same protocol, both with the tail skip on; Strata serves ISTA's IQ3_S model, the one our experts come from,
with its own drafters on.

## NVIDIA (CUDA), one rented RTX 4090

The same code builds and runs with CUDA. Measured on one rented machine, both engines one after the other: an **RTX
4090 24 GB** in PCIe 4.0 x16, an **AMD EPYC 7443** (24 cores), MTP with 2 draft tokens (Strata: its own MTP and suffix
drafters), greedy, 512 tokens (Nov 1):

| case | Avalon | Strata v0.2.9 |
|---|---|---|
| 32k context, short prompt, MTP | **141.9 t/s** | 141.4 t/s |
| 32k context, short prompt, no MTP | 98.0 t/s | 101.5 t/s (suffix drafter only) |
| 32k context, after a 19k prompt, MTP / prefill | **137.7 t/s** / 3,113 t/s | 130.8 t/s / 3,422 t/s |
| 256k context, 128k filled, MTP / prefill | **132.6 t/s** / 3,130 t/s | 123.6 t/s / 4,312 t/s |
| 256k context, 250k filled, MTP / prefill | 123.8 t/s / 2,986 t/s | 128.5 t/s / 4,319 t/s |

VRAM peak ~23.5 GiB of 24 for both. The kernels are still tuned for RDNA3; Strata's prefill is faster on this card.

## Reported by users (not verified here)

Numbers posted by people running Avalon on their own machines, with the conditions they gave; their protocols differ
from the tables above.

| machine | what they measured |
|---|---|
| **Radeon AI PRO R9700 32 GB** (RDNA4, gfx1201), an older 6-core Xeon, 64 GB RAM, Linux | 262k context, MTP: Avalon **86.6 t/s** (85 - 93), prefill 4k / 16k / 32k 1,522 / 1,906 / 1,803 t/s; Strata on the same machine 31.0 t/s (UD-IQ4_XS; 33.8 with IQ3), prefill 988 / 1,837 / 1,872 t/s |
| **RX 7900 XTX 24 GB**, Ryzen 9 5900X, PCIe 4.0 (X570), 64 GB DDR4-3200, Linux | 131k context, `-ub 19072`, `GGML_SCHED_PREFETCH_EXPERTS=6`: prefill 2,024 - 2,043 t/s, generation 112.9 - 122.8 t/s (median 116.5); a later version with `--moe-cache-cpu-overlap 2`: prefill 2,113 - 2,130 t/s |
| **RX 7900 XTX 24 GB**, Ryzen 7 5800X3D, 64 GB RAM, **Windows 11** ([ppkrol's port](https://github.com/ppkrol/Avalon_windows)) | 32k context, MTP, the file cache warm: 83.6 - 92.2 t/s; the first requests after a start are slower while the 64 GB fill |
| **Radeon Pro W7800 48 GB** (RDNA3, 70 CUs) | one card 58 t/s without MTP, 87 with; two cards (all experts in VRAM) 46 and 70: compute-bound once the experts no longer come from RAM, not tuned for it |
| **RX 6800 XT 16 GB** (RDNA2, gfx1030), Ryzen 9 5950X, PCIe 4.0 (B550), 128 GB DDR4-3000, Linux | 262k context, adaptive MTP, no ngram, `-ub 4096`, with #64 and #65; generation over 163 requests replayed from two agent sessions (opencode, Rust code review): median 74 t/s at 16k - 32k, 65 at 32k - 64k, 60 at 64k - 96k, 59 at 96k - 128k, 57 at 128k - 160k; one synthetic 235k-token prompt (numbered lines): prefill 1,230 t/s, then generation 76 t/s (prefill 313 t/s without #64); a third session (Godot project with screenshots, 273 requests, 1 GiB fixed cache reserve): median 53 t/s at 128k - 160k, 50 at 160k - 192k, 52 at 192k - 224k |

The R9700 row is the first one on RDNA4: Strata's own R9700 figures come from its maintainers' machine (DDR5, PCIe 5.0,
125 - 251 GB of RAM), a different desk from this Xeon.

## Qwen4-35B-A3B

ggml-org's MTP head (Q8_0) with `--spec-draft-n-max 2` (the installer uses 4 since Dec 14, #162), greedy, 512 tokens
after the prompt, no prompt cache, medians of 3 runs, one server per run:

| machine | | short chat | 19k | 32k | 65k | 131k | 250k |
|---|---|---|---|---|---|---|---|
| **RX 7900 XT 20 GB**, Ryzen 7 3800XT, DDR4-3200, PCIe 3.0, ROCm 10.2, `-ub 32768` (Dec 7) | generation | 136.9 t/s | 149.7 t/s | 149.2 t/s | - | 135.4 t/s | 127.7 t/s |
| | prefill | - | 6,227 t/s | 6,183 t/s | - | 6,028 t/s | 5,820 t/s |
| **RTX 4070 12 GB** (rented), EPYC 7F52, PCIe 4.0, CUDA 12.8, `-ub 16384` (Dec 7) | generation | 109.6 t/s | 119.8 t/s | 118.3 t/s | 112.2 t/s | 108.1 t/s | 94.5 t/s |
| | prefill | - | 3,947 t/s | 4,031 t/s | 3,923 t/s | 3,753 t/s | 3,489 t/s |

Best single values: 151.4 t/s generation and 6,258 t/s prefill on the 7900 XT; 120.4 t/s and 4,031 t/s on the 4070
(peak VRAM 11.0 GiB, 262k context). On the 12 GB card, `-ub 32768` does not load yet (the load-time reservation
takes the full ubatch's compute buffer): use `-ub 16384`.

Same RTX 4070, against [Strata](https://github.com/Niko1221/Strata) 0.2.28 from its main branch at `209be8e`
(strata-q4-lite engine 0.1.75.1) with its Balanced package (its MTP draft on with 2 tokens, same prompts, one run;
Strata has no `ignore_eos`, so a few of its answers stop before 512 tokens):

| | short chat | 19k | 32k | 65k | 131k | 250k |
|---|---|---|---|---|---|---|
| Avalon generation | **109.6 t/s** | **119.8 t/s** | **118.3 t/s** | **112.2 t/s** | **108.1 t/s** | **94.5 t/s** |
| Strata Balanced generation | 28.8 t/s | 36.5 t/s | 33.9 t/s | 31.6 t/s | 34.9 t/s | 32.3 t/s |
| Avalon prefill | - | **3,947 t/s** | **4,031 t/s** | **3,923 t/s** | **3,753 t/s** | **3,489 t/s** |
| Strata Balanced prefill | - | 480 t/s | 466 t/s | 448 t/s | 427 t/s | 394 t/s |

A 250k-token prompt takes 72 s with Avalon, 10.6 min with Strata Balanced.

## Other measurements

- HRX runtime measurements: [hrx.md](hrx.md).
- Two-GPU pipeline stages: [pipeline.md](pipeline.md).
- RAM cache of experts with 16 / 32 / 64 GB: [ram-cache.md](ram-cache.md).
- Quality (perplexity, GSM8K, quantization): [quality.md](quality.md).

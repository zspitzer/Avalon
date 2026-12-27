# Two ideas behind Avalon

**Squeeze every last drop out of the hardware.** RAM, VRAM, CPU, PCIe link and GPU should all be busy, all the time, at
their limit. No byte of VRAM sits idle: whatever a phase does not need goes back to the expert cache. Compute buffers
are lent to the cache between phases and handed back when a graph needs them, the slots of the prefill prefetch are
borrowed from it, the end of the KV cache past the current context belongs to it until the context grows there, and the
reserve kept outside it is calculated, not guessed. The CPU computes the missing experts while the GPU computes the
cached ones. During prefill the PCIe link prefetches the next experts so the GPU hardly ever waits for them, while during
generation it carries the experts the dispatcher moves to the GPU and the cache fills.

**Optimization in partnership with an AI.** The macro optimizations, the architecture and the way the work flows between
RAM, CPU, PCIe and GPU, come from me and my 30 years of optimization work. The AI first served to build the simulators,
benchmarks and instrumented measurements that made each decision precise. Then every micro optimization, the GPU
kernels and CPU kernels above all, was written entirely by Claude Opus 5.5, with me steering. I am only the driver; the
AI is the engine, and the rest of the car.

## What makes it fast

- **GPU expert cache** (from buun-llama-cpp), grown with the VRAM nobody else uses: compute buffers are lent to the
  cache between phases, the end of the KV cache past the current context too, and the reserve outside the cache is
  calculated (400 MiB).
- **Hosted MoE**: the GPU keeps each MoE block, computes the cached experts while the CPU computes the missing ones, and
  moves one or two missing experts to the GPU when that finishes sooner (all inside the HIP graph).
- **Expert prefetch** during prefill on 4 slots borrowed from the cache, cached experts read in place.
- **A RAM cache of experts** of Avalon's own instead of the page cache ([ram-cache.md](ram-cache.md)): all the experts
  loaded with O_DIRECT when they fit, else an arena of registered slots (buun's idea of a RAM tier), part of it lent to
  the prefill.
- **Sparse attention (QSA) for long contexts**: masks built on the GPU, gathered cells for generation, split kept
  across speculative steps.
- **MTP speculative decoding** with a small draft head (cut LM head over 65k frequent tokens) that shares the main
  model's expert cache, its length chosen token by token (up to 4) from the draft's confidence and the step's cost.
- Fused GPU kernels for generation (a linear-attention layer went from 53 to 39 launches), AVX2 kernels for the experts
  on the CPU, IQ3_K / IQ3_KS types.

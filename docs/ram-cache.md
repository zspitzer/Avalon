# The RAM cache of experts

The experts take ~49 GiB. llama.cpp maps the model file and leaves them to the kernel's page cache, and Avalon registers
them with the GPU driver so that the expert cache copies them without a staging buffer. Two things go wrong with that
when RAM gets short:

- the page cache is shared: any other program (a browser, a build) can push experts out, and they come back from the
  disk at the next page fault, in the middle of a token;
- the GPU driver limits the memory registered by all processes to RAM - RAM/64 - 1.5 GiB. On a 16 or 32 GB machine most
  experts cannot be registered; the GPU then copies them from plain memory, which the driver locks on the fly under the
  same limit, and a long prompt ends in a crash.

So Avalon keeps its experts in RAM it owns, instead of the page cache, and the two are never mixed. At start it looks at
the RAM it can take: the memory available at that moment (not the installed RAM), less a margin, and under the driver's
limit:

- **every expert fits**: they are read once with O_DIRECT into Avalon's own memory, at the same addresses, and
  registered in place. Nothing else can evict them, and the server is at full speed ~20 s after a start from a cold disk.
  This is the case of the 64 GB machine above when it starts with nearly all its RAM free; it is not the case of every
  64 GB machine: with ~51 GiB available at start (a desktop session, other programs), the experts (49.7 GiB) do not fit
  and the arena below holds ~46 GiB of them ([#36](https://github.com/freriadoc/Avalon/issues/36): up in 34 s, 90 t/s on
  a short prompt);
- **they do not fit**: an arena of slots, registered once, as large as the RAM allows (~23 GiB at 32 GB, ~9 GiB at
  16 GB), filled at start with the hottest experts of the shipped ranking and kept by LRU. An expert the CPU or a prompt
  needs that the arena does not hold is read into a slot from the disk with O_DIRECT; the GPU's expert cache is filled
  from the arena only. During a prompt, part of the arena is lent to the prefill's reads and restored before the answer
  starts, as the GPU cache lends VRAM to the compute buffers. The idea of a RAM tier of hot experts under the GPU cache
  comes from buun's expert store.

`GGML_CUDA_MOE_ARENA_MARGIN_MB=N` is the RAM Avalon leaves free when it sizes itself at start (4096 by default): the
experts, or the arena, take the available memory less this margin. Raise it (8192, more) when other programs need RAM
while the server runs, or when the server slows down after a long session: what Avalon registered is not given back, and
a machine short of free RAM pays for it in reclaim. `GGML_CUDA_MOE_ARENA_MB=N` fixes the arena's size instead.

`GGML_CUDA_MOE_ARENA_MB=0` restores the old behavior. On Windows the experts always go through the arena, even when they
all fit (the driver refuses to register the model's file mapping), and it takes at most half the RAM less 4 GiB (~28 GiB
at 64 GB, ~12 GiB at 32 GB; ~6 GiB at 16 GB).

All knobs: [options.md](options.md#ram-cache-of-experts). Qwen4's per-layer embedding table (PLE) follows the same
budget rule (`LLAMA_PLE_RAM`).

## Measured with less RAM

Measured here with less RAM simulated: the server in a memory cgroup of 14 or 28 GB, and the driver's registration limit
lowered to the one of a 16 or 32 GB machine (MTP, 32k context, short prompt, 5 answers of 512 tokens per server):

| RAM | short prompt | after a 19k prompt | prefill of a new 19k prompt | before (page cache) |
|---|---|---|---|---|
| 64 GB | 99.1 t/s | 93.9 t/s | 1,735 t/s | same speed, ready ~3 s later after a start |
| 32 GB | 85.5 - 88.6 t/s (9 servers) | 40.6 - 49.5 t/s | 1,062 - 1,092 t/s | crash at the 19k prompt |
| 16 GB | 48.8 - 50.3 t/s (9 servers) | 30.1 - 38.1 t/s | 475 - 501 t/s | 13 - 17 t/s, crash at the 19k prompt |

The numbers this project gave before for 16 and 32 GB (90 and 89 t/s) were measured with the memory cgroup only: the
driver's limit was still the one of the 64 GB machine, so every expert could be registered, which a real 16 or 32 GB
machine refuses.

## Kernel memory settings

The experts fill most of the RAM and are registered with the GPU driver; when the kernel compacts memory it moves their
pages and the driver stops the GPU until it has remapped them (steps of 0.5 - 2.5 s). The installer checks four settings
and prints them when they are missing; `AVALON_TUNE=1` writes them once to `/etc/sysctl.d/99-avalon-mem.conf` (sudo):

```
vm.compaction_proactiveness = 0
vm.watermark_boost_factor = 0
vm.watermark_scale_factor = 30
vm.compact_unevictable_allowed = 0
```

Why each one:

- `vm.compaction_proactiveness = 0`: no proactive compaction.
- `vm.watermark_boost_factor = 0`: no burst of reclaim and compaction after each fragmentation event.
- `vm.watermark_scale_factor = 30`: kswapd wakes a little earlier, so a prompt's allocations no longer reclaim in the
  server's own thread.
- `vm.compact_unevictable_allowed = 0`: compaction leaves the pages the server mlocks (its experts) where they are.

The launcher also runs the server in a systemd scope that never swaps (no root needed):
`systemd-run --user --scope -q -p MemorySwapMax=0`. Measured here with the first three settings: no GPU stall over 10
servers at 64, 32 and 16 GB.

The server also locks its experts in RAM (`mlock`), which needs an unlimited memlock limit (`ulimit -l`; the installer
prints how to lift it). With the fourth setting the kernel's compaction then never moves them (first 19k prompt: 0.8 -
1.2 s of stalls in 2 servers of 3 unlocked, none locked). `GGML_CUDA_MOE_MLOCK=0` leaves them unlocked. See
[options.md](options.md#ram-cache-of-experts) for `GGML_CUDA_MOE_MLOCK`, `GGML_CUDA_MOE_PIN_DIRECT` and
`GGML_CUDA_MOE_ARENA_MARGIN_MB`.

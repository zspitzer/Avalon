# HRX runtime (option, Linux)

[HRX](https://github.com/ROCm/hrx-system) is AMD's experimental HIP runtime (not an official ROCm component).
`AVALON_HRX=1` downloads our build of it (the branch
[`avalon-1222`](https://github.com/freriadoc/hrx-system/tree/avalon-1222): HRX upstream of 15 Dec., the prompt ring's
copies on the SDMA copy engine, on a queue of their own, and HRX's graph pull requests
[#3864](https://github.com/ROCm/hrx-system/pull/3864) and [#3865](https://github.com/ROCm/hrx-system/pull/3865), not yet
merged upstream; glibc 2.27 or later, SHA-256 checked) and the launcher preloads it in place of ROCm's
`libamdhip64.so.7`. `AVALON_HRX=0 avalon-server` goes back to ROCm's for one start.

The runtime is installed by running the installer with `AVALON_HRX=1`; the launcher defaults to HRX when installed that
way, and `AVALON_HRX` overrides it at each start. See
[getting-started.md](getting-started.md#installer-settings-environment).

Measured on an RX 7900 XT (19 Dec.):

- generation step -9% with Qwen3.8-Flash-Next (20.8 against 22.7 - 22.9 ms, MTP);
- -17 to -19% with Qwen4-35B-A3B (DFlash2 drafter, 256-token prompts: 8.8 against 10.6 ms in prose, 10.2 against
  12.6 ms in code);
- prompt processing equal at 4k tokens (5 139 / 5 187 against 5 148 / 5 045 t/s).

Under HRX, sampling runs on the card by default (`-no-bs` turns it off). Measured on a gfx1100 only; the DFlash2 GPU
drafter (`LLAMA_DFLASH_PACK`) is off under HRX (the ggml drafter runs instead).

Our report and prototype motivated HRX's per-device queue policy
([ROCm/hrx-system#3778](https://github.com/ROCm/hrx-system/pull/3778): "The queue footprint reported in #3695 and
@freriadoc's prototype in #3731 motivated the per-device resource policy").

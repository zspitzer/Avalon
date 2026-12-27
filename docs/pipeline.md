# Two-GPU pipeline stages

With two GPUs visible, Avalon runs Qwen4-35B-A3B as a **two-stage pipeline by default**: start it as usual, no flag
needed. (The stock llama.cpp layer split behaviour and other multi-GPU details are in
[multi-gpu.md](multi-gpu.md).)

- **The layers are split** between the GPUs (23 / 25 of the 48 layers by default; `-ts` moves the boundary). Each GPU
  has its own layers, its own part of the KV cache and recurrent states, its own expert cache and its own thread.
- **The prompt is pipelined.** The first GPU works on the next chunk of the prompt while the second finishes the
  current one, and each GPU streams the experts of its own layers through its own PCIe link, so both links are used.
  With two stages, a whole prompt goes through in one call (the batch is raised to the context size).
- **Generation** runs both stages in turn; only the hidden state of the tokens crosses from one GPU to the other.
- **MTP** works as with one GPU: the draft takes the target's rows chunk by chunk on the device.

Measured on 2 x RTX A4000 with MTP, against a plain layer split of the same model:

| | plain layer split | pipeline stages |
|---|---|---|
| prefill, 19k prompt | 1,190 t/s | 1,669 - 1,680 t/s |
| prefill, 60k prompt | 1,079 t/s | 1,761 t/s |
| prefill, 120k prompt | 1,027 t/s | 1,598 t/s |
| generation, one verification step | 35.6 - 35.9 ms | 35.05 ms |

It was also tuned on 2 x RTX 5060 Ti. **It has not run on two AMD GPUs yet**: if you have two, please try it and open an
issue with the server log (`-lv 4`), your GPUs, how they are connected (x16 / x16, x16 / x8, x8 / x8...) and your prompt
and generation speed.

Options:

- `LLAMA_STAGES=0`: no pipeline (to compare with a plain layer split, or with one card).
- `LLAMA_STAGES_FULL_UBATCH_FROM=N` (off by default): a prompt of N tokens or more runs each stage at the whole ubatch
  instead of half of it, which copies fewer expert bytes per token where the PCIe link is the limit.
- `GGML_MOE_CACHE_LAYER_DEVICE=1` with `LLAMA_STAGES=0`, experimental: the second GPU only adds **expert cache**; the
  dense weights, the KV and the prefill stay on the first GPU.

More than two GPUs is untested.

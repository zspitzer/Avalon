# Qwen4-35B-A3B

Qwen4-35B-A3B (256 experts, 40 layers) came out on Dec 4, 2026, and three users had it running on Avalon the same day,
each on their own card: [ParadiceNZ](https://github.com/ParadiceNZ) (RX 7800 XT, Windows),
[bilboquet](https://github.com/bilboquet) (RX 6800 XT) and [Mariomarquezt](https://github.com/Mariomarquezt)
(RX 7900 XTX); they compared their ports and picked the best parts of each in
[#93](https://github.com/freriadoc/Avalon/issues/93). Five of ParadiceNZ's fixes are merged (#94 - #98):

- the QSA attention for a GQA ratio of 8 (Qwen4's ran on the CPU);
- the hosted MoE wait;
- no shared-expert fusion for experts in host memory;
- the exit after a draft model that failed to load;
- a card left without cache memory.

`main` now loads the stock GGUFs with their [#100](https://github.com/freriadoc/Avalon/pull/100) (ParadiceNZ's split of
the merged tensors at load, bilboquet's `qwen4` pre-tokenizer) and has three more expert types from ik_llama.cpp
(IQ4_K, IQ5_K, IQ6_K) with FP16 prompt kernels at Qwen4's shape.

The Avalon quantization ([freriadoc/Qwen4-35B-A3B-Avalon-GGUF](https://huggingface.co/freriadoc/Qwen4-35B-A3B-Avalon-GGUF))
is installed with `AVALON_MODEL=qwen4` (or the installer's question). It is a hybrid 5-bit mix; the quantization and
quality numbers are in [quality.md](quality.md#qwen4-35b-a3b).

## Hyper-connection weights

The published GGUF originally had its 120 `hc_ffn_*` tensors in BF16 (the attention side's were Q8_0); they are now
Q8_0 too. `AVALON_HC_BF16=1` at install uses the BF16 ones (`hc-bf16/` in the repository) instead. Measured quality and
speed effects: [quality.md](quality.md#hyper-connection-ffn-weights).

## Language fix

Qwen4 sometimes drifts into Chinese characters when it answers in another language. LPFchan's LoRA (Apache 2.0, 18 MB,
on the LM head only) corrects it; the installer downloads it (`SKIP_LANGFIX=1` skips it) and `AVALON_LANGFIX=1
avalon-server` loads it (`AVALON_LANGFIX=0.5` for half its strength). It stays off by default; the measured quality and
language effect are in [quality.md](quality.md#language-fix-optional).

## Speed

Speed results and the comparison against Strata are in [performance.md](performance.md#qwen4-35b-a3b). Avalon serves
Qwen4 with ggml-org's shared Q8_0 MTP head (`MTP/mtp-Qwen4-35B-A3B-shared-Q8_0.gguf`) and
`--spec-type draft-mtp --spec-draft-n-max 4 -ubd 1024`. Best single values measured: 151.4 t/s generation and 6,258 t/s
prefill on the RX 7900 XT; 120.4 t/s and 4,031 t/s on the RTX 4070.

See [mtp.md](mtp.md) for the draft vocabulary and adaptive draft length, [getting-started.md](getting-started.md) for
install/build/run and the launcher, and [options.md](options.md) for the Qwen4/QSA environment variables.

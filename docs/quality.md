# Quality

## Qwen3.8-Flash-Next

Speed does not come from a smaller model. Perplexity, 8 x 4,096 tokens of external texts (*War and Peace*, *Les
Misérables*, SQLite and CPython sources; lower is better):

| quantization | English | French | code |
|---|---|---|---|
| Unsloth UD-Q4_K_XL (104 GB) | 1.316 | 3.581 | 1.325 |
| Unsloth UD-IQ4_XS | 1.401 | 3.841 | 1.343 |
| **Avalon IQ3_KS hybrid (the model above)** | **1.443** | **3.857** | **1.331** |
| ISTA GSQ-RCO IQ3_S (served by Strata above) | 1.469 | 3.932 | 1.338 |
| AtomicChat AD-4.27bpw | 1.509 | 4.073 | 1.347 |
| ISTA GSQ-RCO IQ3_XXS | 1.596 | 4.294 | 1.364 |

The hybrid keeps ISTA's experts and requantizes the up/gate tensors of 27 layers from the original BF16 weights with an
importance matrix: it beats the IQ3_S model Strata runs on all three texts and comes close to Unsloth's UD-IQ4_XS.

The KV cache in q8_0 / q4_0 adds 0.016 of KL divergence over f16 at 32 - 64k of context (same English text, measured on
an earlier quantization of the model).

The MTP draft head agrees with the model on 80.7% of the positions of a fixed text (teacher-forced); in greedy
generation its acceptance follows the text: 0.55 - 0.65 on prose, up to ~0.95 on code or copied passages.

GSM8K (the first 200 problems of the test set, greedy, 4,096 tokens at most): **Avalon 196 / 200 (98.0%), Strata 196 /
200 (98.0%)** on ISTA's IQ3_S.

The route tail skip (`GGML_CUDA_MOE_TAIL_SKIP`, default on for Qwen3.8) changes the output; GSM8K is the same with and
without it.

## Qwen4-35B-A3B

The Avalon GGUF is a hybrid 5-bit mix (5.09 bits per expert weight): gate / up IQ4_K + down IQ5_K in layers 4 - 33,
gate / up IQ5_K + down IQ6_K in the first 4 and last 6 layers; attention, SSM and the shared expert in Q8_0 (some
tensors BF16), the per-layer embedding table in Q5_1. Against the BF16 model on Strata's `quant_quality` set (5 x 1,000
tokens: code, docs, English, multilingual, agent):

| quant | bits / expert weight | top-1 agreement | mean KL | KL p99 |
|---|---|---|---|---|
| **Avalon hybrid 5-bit** | 5.09 | **92.39 %** | **0.0621** | **1.03** |
| Strata Balanced | 4.85 | 91.71 % | 0.0676 | 1.15 |
| Unsloth UD-Q4_K_XL | 5.32 | 91.27 % | 0.0723 | 1.31 |
| ggml-org Q4_K | 4.50 | 90.67 % | 0.0917 | 1.57 |

### Hyper-connection FFN weights

The published GGUF originally had its 120 `hc_ffn_*` tensors in BF16 (the attention side's are Q8_0). Since Dec 14 they
are Q8_0 too; the measured effect on an RX 6800 XT, an RX 7800 XT and an RX 7900 XT:

- decode step -2.4 to -4.8% on an RX 6800 XT, generation +3.0 to +5.7% on an RX 7800 XT, step -1.5% on an RX 7900 XT
  (bilboquet and valantur, [#148](https://github.com/freriadoc/Avalon/issues/148)).
- quality against BF16 with the experts on the CPU (deterministic): mean KL +0.0027 (0.0591 to 0.0618 on 23 x 1,000
  tokens, 0.0660 to 0.0687 on Strata's set), top-1 -0.2 point, KL p99 unchanged.

`AVALON_HC_BF16=1` at install takes the BF16 ones (`hc-bf16/` in the repository) instead; see
[qwen4.md](qwen4.md#hyper-connection-weights).

### Language fix (optional)

Qwen4 sometimes drifts into Chinese characters when it answers in another language. LPFchan's LoRA (Apache 2.0, 18 MB,
on the LM head only) corrects it. Measured here: answers with Han characters outside Japanese, 7 of 18 to 1 of 18 (7
languages, 3 seeds); on the quality set above, perplexity +0.9% (+3.4% on its docs part, -0.3% on its multilingual
part), so it stays off by default; generation 1.5% slower over three answers (its text differs). Enable it with
`AVALON_LANGFIX=1` (or a strength), see [qwen4.md](qwen4.md#language-fix).

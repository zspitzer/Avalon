<p align="center"><img src="media/avalon-logo.png" alt="Avalon" width="400"></p>

# Avalon

**98 tokens/s on an AMD RX 7900 XT (PCIe 3.0, Ryzen 7 3800XT, 64 GB DDR4) for Qwen3.8-Flash-Next (125B MoE).**
**16 GB of RAM is enough:** the 89 GiB model runs at ~49 tokens/s with 16 GB and ~88 with 32 GB, thanks to Avalon's own
RAM cache of experts ([ram-cache.md](docs/ram-cache.md)).

**Qwen4-35B-A3B: up to 151 tokens/s and 6,258 t/s prefill on the same RX 7900 XT, 120 t/s and 4,031 t/s on a 12 GB
RTX 4070, up to 250k of context, with a hybrid 5-bit quant closer to BF16 than UD-Q4_K_XL** ([qwen4.md](docs/qwen4.md)).

Avalon is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) built first for
[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (512 experts, 10 active, 48 layers), now also for
Qwen4-35B-A3B, on one consumer GPU with the experts in system RAM. It is not tuned on a flagship machine: every number
comes from a desktop most people would call old. The measurements and hardware are in [performance.md](docs/performance.md).

## Highlights

- **Qwen3.8-Flash-Next**: 66.1 t/s generation without MTP, **98.4 t/s** with MTP on an RX 7900 XT; 44% faster than
  Strata with MTP.
- **Qwen4-35B-A3B**: up to 151 t/s generation and 6,258 t/s prefill; quality closer to BF16 than Strata Balanced and
  Unsloth UD-Q4_K_XL.
- **NVIDIA (CUDA)**: 141.9 t/s on a rented RTX 4090 with MTP.
- **Two GPUs**: Qwen4-35B-A3B runs as a two-stage pipeline by default ([pipeline.md](docs/pipeline.md)).

Design and ideas are in [design.md](docs/design.md).

## Install and run

```bash
curl -fsSL https://raw.githubusercontent.com/freriadoc/Avalon/main/install.sh | bash
avalon-server          # OpenAI-compatible API on http://127.0.0.1:8080; extra arguments go to llama-server
```

The installer checks the machine, builds `llama-server` for the detected GPU, downloads a model with its MTP head,
verifies the files and installs the `avalon-server` launcher. Installer settings, building by hand, the full
`llama-server` command and the `avalon-server` launcher settings are in
[getting-started.md](docs/getting-started.md).

## Documentation

| document | what is in it |
|---|---|
| [getting-started.md](docs/getting-started.md) | installer and launcher settings, build from source (ROCm, CUDA), run by hand |
| [options.md](docs/options.md) | Avalon command-line flags and runtime environment variables, grouped by subsystem |
| [performance.md](docs/performance.md) | speed tables, engine comparisons, NVIDIA and user measurements |
| [quality.md](docs/quality.md) | perplexity, GSM8K, quantization quality, hyper-connection weights, language fix |
| [ram-cache.md](docs/ram-cache.md) | the RAM cache of experts, low-RAM measurements, kernel memory settings |
| [mtp.md](docs/mtp.md) | MTP speculative decoding, adaptive draft length, draft vocabularies |
| [pipeline.md](docs/pipeline.md) | two-GPU pipeline stages |
| [qwen4.md](docs/qwen4.md) | Qwen4-35B-A3B specifics, hyper-connection weights, language fix |
| [hrx.md](docs/hrx.md) | optional HRX runtime (Linux, AMD) |
| [vision.md](docs/vision.md) | image input and the vision projector |
| [lemonade.md](docs/lemonade.md) | running Avalon under Lemonade (untested) |
| [design.md](docs/design.md) | what makes it fast |
| [tuning.md](docs/tuning.md) | internal and experimental environment variables (not a supported interface) |
| [credits.md](docs/credits.md) | credits and licenses of components |
| [tools/server/README.md](tools/server/README.md) | stock llama.cpp server options |
| [docs/speculative.md](docs/speculative.md) | stock llama.cpp speculative decoding options |
| [docs/build.md](docs/build.md) | stock llama.cpp build options |

## Limits

- **One model.** Avalon is tuned for Qwen3.8-Flash-Next; the GGUF files above use types and a layout stock llama.cpp
  does not have. Qwen4-35B-A3B runs too ([qwen4.md](docs/qwen4.md)). Other models run as in llama.cpp, without the
  expert cache work.
- **GPUs measured.** One AMD GPU (RDNA3; RDNA4 and RDNA2 by users) and pairs of NVIDIA GPUs with the pipeline stages (see
  [pipeline.md](docs/pipeline.md)). Two AMD GPUs and more than two GPUs: untested.
- **Tuned on RDNA3 with ROCm 7.2 and 10.2.** CUDA builds and was measured on rented RTX 4090s; its kernels are not tuned
  for NVIDIA yet, and the installer is ROCm only. RDNA4 runs (reported on an R9700) and so does RDNA2 (reported on an
  RX 6800 XT), not measured here; the chunked prompt GDN kernel is RDNA3-only.
- **Windows:** ported by [ppkrol](https://github.com/ppkrol/Avalon_windows) (HIP SDK 7.2, measured on a 7900 XTX) and
  merged here; a Windows installer is being tested.
- **Base:** llama.cpp master up to Oct 31, 2026 (merged that day, a few commits left out for speed or overlap).

## License

MIT, as llama.cpp. The model files are under the Qwen Community License 1.0.

## Credits

See [credits.md](docs/credits.md).

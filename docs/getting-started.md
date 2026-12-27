# Install and run

Avalon is built on llama.cpp. This page covers the one-command installer, building from source, and running
`llama-server` / the `avalon-server` launcher by hand. The flags and environment variables themselves are listed in
[options.md](options.md).

## Install (one command)

```bash
curl -fsSL https://raw.githubusercontent.com/freriadoc/Avalon/main/install.sh | bash
```

The installer checks the machine (Linux, AVX2, ROCm 10.x or 7.x, an RDNA3 GPU, or RDNA4: reported working on a Radeon AI
PRO R9700, or RDNA2: reported working on an RX 6800 XT, both not measured here; 16 GB of RAM or more, ~98 GiB of disk),
builds `llama-server` for the detected GPU, asks which model to install, downloads it with its MTP head (resumable),
verifies every file against its SHA-256 on Hugging Face and installs an `avalon-server` launcher in `~/.local/bin` with
the command of [Run by hand](#run-by-hand). Two models are available:

- **Qwen3.8-Flash-Next** (~89 GiB, the reference)
- **[Qwen4-35B-A3B](qwen4.md)** (~39 GiB, with ggml-org's MTP head, measured with 64 GB of RAM)

Each gets its own launcher, `avalon-server-qwen3.8` and `avalon-server-qwen4`; `avalon-server` starts the one installed
last.

### Installer settings (environment)

| variable | default | meaning |
|---|---|---|
| `AVALON_MODEL` | asked in a terminal, else `qwen3.8` | `qwen3.8` or `qwen4` |
| `AVALON_DIR` | `~/Avalon` | source tree (cloned or updated with `git pull --ff-only`) |
| `MODEL_DIR` | `~/Avalon-models/<model repository>` | where the model files are downloaded |
| `BIN_DIR` | `~/.local/bin` | where the launchers are installed |
| `JOBS` | `nproc` | build jobs |
| `ROCM_PATH` | `/opt/rocm` | ROCm installation |
| `AMDGPU_TARGETS` | auto-detected from `rocminfo` | skip GPU detection, e.g. `gfx1100`, `gfx1201`, `gfx1030` |
| `SKIP_MODEL=1` | off | build only, download nothing |
| `SKIP_VISION=1` | off | do not download the vision projector (`mmproj`) |
| `SKIP_LANGFIX=1` | off | Qwen4: do not download the language-fix LoRA (an option of the launcher, see [qwen4.md](qwen4.md)) |
| `FORCE=1` | off | continue past a failed check |
| `AVALON_TUNE=1` | off | write the kernel memory settings to `/etc/sysctl.d/99-avalon-mem.conf` with `sudo` (see [ram-cache.md](ram-cache.md#kernel-memory-settings)) |
| `AVALON_DRAFT_VOCAB` | asked in a terminal, else `auto` | MTP draft vocabulary: `auto`, `en-fr`, `cjk`, `latin`, `fr`, `cyrillic`, `arabic`, `en` or `full` (see [mtp.md](mtp.md#draft-vocabulary)) |
| `AVALON_HC_BF16=1` | off | Qwen4: use the BF16 hyper-connection FFN weights (`hc-bf16/`) instead of the published Q8_0 ones (see [qwen4.md](qwen4.md#hyper-connection-weights)) |
| `AVALON_HRX=1` | off | download AMD's experimental HRX runtime and make the launcher use it by default (see [hrx.md](hrx.md)) |

The installer also prints the recommended kernel memory settings and memlock limit when they are missing; see
[ram-cache.md](ram-cache.md#kernel-memory-settings).

### Launcher settings (`avalon-server`)

`avalon-server` accepts extra arguments and forwards them to `llama-server` (for example `avalon-server -c 65536` for a
smaller context). Settings read at start:

| variable | default | meaning |
|---|---|---|
| `AVALON_DRAFT_VOCAB` | value chosen at install | MTP draft vocabulary; `auto` is resolved from the computer's languages at each start |
| `AVALON_HRX` | `1` if installed with `AVALON_HRX=1`, else `0` | `1` preloads the HRX runtime; `0` uses ROCm's runtime for this start |
| `AVALON_LANGFIX` | off | Qwen4 only: `1` loads the language-fix LoRA at full strength, another value (e.g. `0.5`) loads it scaled; `0` keeps it off |
| `HOST` | `127.0.0.1` | listen address |
| `PORT` | `8080` | listen port |

The launcher runs the server in `systemd-run --user --scope -p MemorySwapMax=0` when available (no root needed), so the
kernel leaves the experts and the GPU's host buffers in place; without systemd it starts the server directly.

On Windows, the ported `scripts/avalon-server.cmd` launcher takes `AVALON_MODEL`, `MODEL_DIR`, `ROCM_PATH` / `HIP_PATH`,
`SERVER`, `AVALON_DRAFT_VOCAB`, `AVALON_LANGFIX`, `HOST`, `PORT` and `LLAMA_API_KEY`, and forwards extra arguments to
`llama-server`. See [ppkrol's Windows port](https://github.com/ppkrol/Avalon_windows).

## Build from source

### Linux, ROCm

Tested on gfx1100 (RX 7900 XT / XTX) with **ROCm 10.2.0** (recommended) and 7.2.4. ROCm 10.2 needs no root: AMD's archive
can be unpacked anywhere (gfx110X is RDNA3; RDNA4 takes `gfx120X-all`, RDNA2 `gfx103X-all`), the Linux kernel's own
`amdgpu` driver is enough.

```bash
mkdir -p ~/rocm-10.2 && curl -fL https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx110X-all-10.2.0.tar.gz \
  | tar -xz -C ~/rocm-10.2
export ROCM_PATH=~/rocm-10.2      # or /opt/rocm for a ROCm 7.x installed with amdgpu-install

git clone https://github.com/freriadoc/Avalon && cd Avalon
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$ROCM_PATH \
  -DCMAKE_C_COMPILER=$ROCM_PATH/bin/amdclang -DCMAKE_CXX_COMPILER=$ROCM_PATH/bin/amdclang++ \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++ -DCMAKE_HIP_FLAGS="-isystem $ROCM_PATH/include"
cmake --build build -j$(nproc) --target llama-server
```

`-isystem` puts this ROCm's HIP headers first: where a distribution also ships HIP's headers in `/usr/include/hip`
(Ubuntu 26.04), the compiler would otherwise take those and fail (`__ocml_exp10_f32` undeclared). The binary finds
ROCm's libraries by its own path, nothing to set when running it.

Measured on the RX 7900 XT (Nov 24, 256k context, MTP): prefill at 32k / 131k 3,225 / 3,330 t/s against 2,888 / 3,112 with
7.2.4 (the first servers, alternated, the card cool; over an hour of servers in a row the card heats and 131k drops to
2,740 - 3,290 t/s); the same generation (replay at a fixed text: step 19.61 against 19.60 ms, 8 runs each); no crash or
hang in 14 servers and 24 replays.

### Linux, CUDA

Tested with CUDA 12.4 on an RTX 4090 (`89`; set your GPU's architecture). The installer is ROCm only.

```bash
git clone https://github.com/freriadoc/Avalon && cd Avalon
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target llama-server
```

More build options are in the stock [build documentation](build.md).

## Run by hand

```bash
hf download freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF --local-dir Qwen3.8-Flash-Next-Avalon-GGUF
cd Qwen3.8-Flash-Next-Avalon-GGUF
../Avalon/build/bin/llama-server -m Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf \
  -c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 \
  -md MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf --spec-type ngram-simple,draft-mtp \
  -ubd 256 -ctkd q8_0 -ctvd q8_0
```

Nothing else is required: `--fit` (on by default) places the dense weights on the GPU and the experts in RAM, the expert
cache takes the rest of the VRAM, and the cache is prefilled from `moe-cache-ranking.bin` next to the model.

- `-ub 32768` is a ceiling: each prompt runs in the largest ubatch the expert cache can lend VRAM for (about 20,500
  tokens with 4 GiB less VRAM, 4,800 with 8 GiB less). On the RX 7900 XT it gives 11 - 20% more prefill than `-ub 9536`
  (3,080 / 3,016 t/s at 32k / 131k, ROCm 7.2.4).
- `--parallel 1` matters: other slots would keep their part of the KV cache.
- `-md` / `--spec-type` / `-ubd` / `-ctkd` / `-ctvd` configure the MTP draft; see [mtp.md](mtp.md). The MTP draft's
  length is chosen token by token up to `--spec-draft-n-max` (4 by default); `LLAMA_MTP_ADAPT=0` drafts
  `--spec-draft-n-max` tokens every step, as before.
- On NVIDIA, backend sampling is on by default: the target's argmax runs on the GPU instead of over 248k logits on the
  CPU, 6% faster per step on the RTX 4090 (neutral on the RX 7900 XT, where it stays off; `-bs` / `-no-bs` force it).
- Images: a vision projector (`mmproj`) adds image input; see [vision.md](vision.md).
- Other models run as in stock llama.cpp, without the expert cache work; see [Limits](../README.md#limits).

For Qwen4-35B-A3B the command differs (`-md MTP/mtp-Qwen4-35B-A3B-shared-Q8_0.gguf`, `--spec-type draft-mtp`); the
installer generates it. See [qwen4.md](qwen4.md) and [options.md](options.md).

## Lemonade

See [lemonade.md](lemonade.md) for running Avalon's `llama-server` under [Lemonade](https://github.com/lemonade-sdk/lemonade)
(untested).

## Images

See [vision.md](vision.md).

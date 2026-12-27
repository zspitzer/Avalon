# Credits

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and the ggml authors: the base.
- [buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp) (spiritbuun): Avalon started as a branch of buun and is
  built on its GPU expert cache and LFU admission; buun's expert heat profile recorded the shipped
  `moe-cache-ranking.bin`, and the expert arena in RAM follows buun's RAM tier of hot experts. Thank you.
- [thecodacus](https://github.com/thecodacus): the expert prefetch.
- [ParadiceNZ](https://github.com/ParadiceNZ), [bilboquet](https://github.com/bilboquet) and
  [Mariomarquezt](https://github.com/Mariomarquezt): Qwen4-35B-A3B on Avalon the day it came out, and its first fixes
  ([#93](https://github.com/freriadoc/Avalon/issues/93), #94 - #98).
- [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (Iwan Kawrakow): the IQ3_K and IQ3_KS types, the shared MTP
  head support.
- [Strata](https://github.com/Niko1221/Strata) (Niko1221): the expert ranking format, the preload idea, and the MTP
  draft vocabularies by language with their choice by the computer's languages (`data/draft-vocab`, MIT).
- [drluoto / Vitronia](https://github.com/drluoto/llama.cpp/tree/frspec-qwen4exp-strix): the FR-Spec token frequency map
  and list behind `data/draft-vocab/en-fr.bin` (MIT).
- [Unsloth](https://huggingface.co/unsloth): the MTP head we requantized.
- [ISTA-DASLab](https://huggingface.co/ISTA-DASLab), [AtomicChat](https://huggingface.co/AtomicChat),
  [drluoto / Vitronia](https://huggingface.co/drluoto): the quantizations and the FR-Spec token list our GGUF files are
  built from.
- [Qwen](https://huggingface.co/Qwen): the model.
- [QEngine](https://github.com/bpx03/QEngine) (bpx03, Krzysztof Jagus, MIT, `licenses/LICENSE-qengine`): the kernels of
  Qwen4's hyper-connections on NVIDIA with their weights in tiles.
- [HRX](https://github.com/ROCm/hrx-system) (AMD, Apache 2.0 with LLVM exceptions, `licenses/LICENSE-hrx`): the optional
  HIP runtime the installer downloads with `AVALON_HRX=1`, built from our branch of it.

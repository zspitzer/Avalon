#!/usr/bin/env python3
"""Card-free check of a DFlash2 draft GGUF against Avalon's loader and a target GGUF.

Requirements read from common/speculative.cpp:1635-1680 and :3855, src/models/dflash.cpp:37:
  general.architecture == "dflash"  (auto-detect -> draft-dflash / draft-dspark)
  dflash.target_layers non-empty    (required by llama_model_dflash::load_arch_hparams)
  dflash.selector_top_k > 0         (is_dflash2, LLAMA_DFLASH_PACK eligibility)

Optional --target <target.gguf> also checks, without loading any weights:
  identical tokenizer.ggml.tokens table
  matching tokenizer.ggml.pre / .model
  dflash.target_layers within the target's main layer count
  dflash.embedding_length == target's qwen4exp.embedding_length
  trained draft capacity (block_size - 1) >= --dmax (default 7)

No numpy needed, so this runs anywhere Python 3 is available.
"""

import argparse
import struct
import sys
from collections import OrderedDict


def read_gguf(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", "not a GGUF file"
        version = struct.unpack("<I", f.read(4))[0]
        ntensors, nkv = struct.unpack("<QQ", f.read(16))

        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def read_val(t):
            fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I",
                    5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            if t in fmts:
                return struct.unpack(fmts[t], f.read(struct.calcsize(fmts[t])))[0]
            if t == 8:
                return read_str()
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                return [read_val(et) for _ in range(n)]
            raise ValueError(f"unknown GGUF value type {t}")

        kv = OrderedDict()
        for _ in range(nkv):
            k = read_str()
            t = struct.unpack("<I", f.read(4))[0]
            kv[k] = read_val(t)

        tensors = []
        for _ in range(ntensors):
            name = read_str()
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            dtype = struct.unpack("<I", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            tensors.append((name, dims, dtype, offset))
    return version, kv, tensors


def check_draft(path, dmax):
    version, kv, tensors = read_gguf(path)
    print(f"draft     : {path}")
    print(f"gguf v{version} | tensors: {len(tensors)} | kv keys: {len(kv)}")

    arch = kv.get("general.architecture")
    print(f"arch      : {arch}")
    print(f"name      : {kv.get('general.name')}")
    print(f"tokenizer : {kv.get('tokenizer.ggml.model')} / {kv.get('tokenizer.ggml.pre')}")

    for k in sorted(kv):
        if k.startswith("dflash."):
            v = kv[k]
            if isinstance(v, list):
                print(f"{k:28s}: [{len(v)}] {v[:16]}{' ...' if len(v) > 16 else ''}")
            else:
                print(f"{k:28s}: {v}")

    for prefix in ("blk.", "selector_", "token_embd", "output_norm", "markov_"):
        hits = [n for n, _, _, _ in tensors if n.startswith(prefix)]
        print(f"tensors {prefix:12s}: {len(hits)}"
              + (f" (e.g. {', '.join(hits[:3])})" if hits else ""))

    errs = []
    if arch != "dflash":
        errs.append(f"general.architecture is {arch!r}, expected 'dflash'")
    tids = kv.get("dflash.target_layers")
    if not isinstance(tids, list) or len(tids) == 0:
        errs.append("missing or empty dflash.target_layers")
    top_k = kv.get("dflash.selector_top_k", 0)
    if not isinstance(top_k, int) or top_k <= 0:
        errs.append("dflash.selector_top_k <= 0 (not DFlash2; is_dflash2 false)")
    if not any(n.startswith("selector_predecessor") for n, _, _, _ in tensors):
        errs.append("missing selector_predecessor tensor")
    block_size = kv.get("dflash.block_size", 0)
    if block_size - 1 < dmax:
        errs.append(f"block_size {block_size} supports at most {block_size - 1} drafts, dmax {dmax} too high")
    if kv.get("tokenizer.ggml.pre") != "qwen4":
        errs.append("tokenizer.ggml.pre != 'qwen4' (target vocab mismatch)")

    print(f"\nmax drafts for block_size {block_size}: {block_size - 1}"
          + (" (dspark anchor-first: full block)" if not top_k else ""))
    return kv, errs


def check_target(target_path, dkv):
    _, tkv, _ = read_gguf(target_path)
    print(f"\ntarget    : {target_path}")
    arch = tkv.get("general.architecture")
    print(f"arch      : {arch} | blocks: {tkv.get(arch + '.block_count') if arch else '?'}")

    errs = []
    if dkv.get("tokenizer.ggml.tokens") != tkv.get("tokenizer.ggml.tokens"):
        errs.append("tokenizer.ggml.tokens table differs from target")
    for k in ("tokenizer.ggml.pre", "tokenizer.ggml.model"):
        if dkv.get(k) != tkv.get(k):
            errs.append(f"{k} differs from target: {dkv.get(k)!r} vs {tkv.get(k)!r}")

    main_blocks = (tkv.get(arch + ".block_count", 0) - 1) if arch else 0
    tids = dkv.get("dflash.target_layers") or []
    bad = [i for i in tids if not isinstance(i, int) or i < 0 or i >= main_blocks]
    if bad:
        errs.append(f"dflash.target_layers outside target main layers [0,{main_blocks}): {bad}")

    n_embd_t = tkv.get(arch + ".embedding_length") if arch else None
    n_embd_d = dkv.get("dflash.embedding_length")
    if n_embd_t is not None and n_embd_d != n_embd_t:
        errs.append(f"dflash.embedding_length {n_embd_d} != target {n_embd_t}")
    print(f"token table: {len(tkv.get('tokenizer.ggml.tokens', []))} tokens, "
          f"identical={dkv.get('tokenizer.ggml.tokens') == tkv.get('tokenizer.ggml.tokens')}")
    print(f"extract    : {tids} of {main_blocks} main target layers, n_embd {n_embd_d}")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("draft", help="DFlash2 draft GGUF")
    ap.add_argument("--target", help="target GGUF for compatibility check")
    ap.add_argument("--dmax", type=int, default=7, help="planned --spec-draft-n-max (default 7)")
    a = ap.parse_args()

    dkv, errs = check_draft(a.draft, a.dmax)
    if a.target:
        errs += check_target(a.target, dkv)

    if errs:
        print("\nFAIL:")
        for e in errs:
            print("  -", e)
        return 1
    print("\nPASS: compatible draft-dflash (DFlash2) for Avalon")
    print(f"flags: --spec-type draft-dflash --spec-draft-n-max {a.dmax} "
          f"-ngld 99 -ubd 256   (auto-detected, no code changes needed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

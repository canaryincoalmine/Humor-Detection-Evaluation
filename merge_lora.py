"""Merge a LoRA adapter (from colab_finetune_urfunny.ipynb) into Llama-3.1-8B-Instruct.

Works one tensor at a time and writes ~1 GB shards, so it needs only a few GB of RAM and no GPU or peft:

    python merge_lora.py models/urfunny-adapter models/llama-3.1-8b-urfunny-ft

The result is an ordinary model folder, evaluated the same way as the Together fine-tune:

    python compare_models.py --hf_model models/llama-3.1-8b-urfunny-ft --hf_label "Llama-3.1-8B fine-tuned (UR-FUNNY)" --load_in_4bit
"""
import argparse
import json
import os
import re
import shutil

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

def load_lora(adapter_dir):
    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        cfg = json.load(f)
    if cfg.get("use_rslora") or cfg.get("use_dora"):
        raise SystemExit("rsLoRA / DoRA adapters are not supported")
    lora = {}
    with safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), "pt") as f:
        for key in f.keys():
            m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", key)
            if not m:
                raise SystemExit(f"Unexpected tensor in adapter: {key}")
            lora.setdefault(m.group(1) + ".weight", {})[m.group(2)] = f.get_tensor(key).float()
    return cfg, lora


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--base", default=None, help="Base model (default: the one named in adapter_config.json)")
    ap.add_argument("--shard_gb", type=float, default=1.0)
    args = ap.parse_args()

    cfg, lora = load_lora(args.adapter_dir)
    scale = cfg["lora_alpha"] / cfg["r"]
    base = args.base or cfg["base_model_name_or_path"]
    base_dir = base if os.path.isdir(base) else snapshot_download(base, allow_patterns=["*.json", "*.safetensors"])
    print(f"base {base}, {len(lora)} LoRA layers, r={cfg['r']}, scale={scale}")

    index_path = os.path.join(base_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
    else:
        shards = ["model.safetensors"]

    os.makedirs(args.out_dir, exist_ok=True)
    weight_map, written, buf, buf_bytes, total, merged = {}, [], {}, 0, 0, set()

    def flush():
        nonlocal buf, buf_bytes
        if buf:
            name = f"part-{len(written) + 1:05d}.safetensors"
            save_file(buf, os.path.join(args.out_dir, name), metadata={"format": "pt"})
            written.append((name, list(buf)))
            buf, buf_bytes = {}, 0

    for shard in shards:
        with safe_open(os.path.join(base_dir, shard), "pt") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                if key in lora:
                    ab = lora[key]
                    t = (t.float() + scale * (ab["B"] @ ab["A"])).to(t.dtype)
                    merged.add(key)
                buf[key] = t.contiguous()
                nbytes = t.numel() * t.element_size()
                buf_bytes += nbytes
                total += nbytes
                if buf_bytes >= args.shard_gb * 1e9:
                    flush()
        print("done", shard)
    flush()

    missing = set(lora) - merged
    if missing:
        raise SystemExit(f"{len(missing)} LoRA layers had no matching base weight, e.g. {sorted(missing)[0]}")

    # Rename to the usual model-0000i-of-0000n names and write the index.
    n = len(written)
    for i, (tmp, keys) in enumerate(written, 1):
        final = f"model-{i:05d}-of-{n:05d}.safetensors"
        os.replace(os.path.join(args.out_dir, tmp), os.path.join(args.out_dir, final))
        weight_map.update({k: final for k in keys})
    with open(os.path.join(args.out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)
    # Config, generation config, tokenizer and chat template files come from the base model unchanged.
    for name in os.listdir(base_dir):
        src = os.path.join(base_dir, name)
        if os.path.isfile(src) and not name.endswith(".safetensors") and name != "model.safetensors.index.json":
            shutil.copyfile(src, os.path.join(args.out_dir, name))
    print(f"merged {len(merged)} layers -> {args.out_dir} ({n} shards, {total / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()

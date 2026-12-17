#!/usr/bin/env python3
"""Generate pinned offline RULER stress-test manifests (hard tasks + 32K/64K) on CPU.

Uses the exact pinned third_party/RULER checkout and local Qwen3-4B tokenizer
snapshot without modifying any existing pilot/final manifests.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT.parent / "third_party/RULER"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
TOKENIZER_SNAPSHOT = (
    ROOT.parent
    / ".cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots"
    / MODEL_REVISION
)
OUT_DIR = ROOT / "data/ruler/stress"

TASK_SCRIPT = {
    "niah": "niah.py",
    "variable_tracking": "variable_tracking.py",
    "common_words_extraction": "common_words_extraction.py",
    "freq_words_extraction": "freq_words_extraction.py",
}

# (task_name, context_tokens, count, seed)
STRESS_CELLS = [
    ("niah_multikey_3", 8192, 20, 81101),
    ("niah_multikey_3", 16384, 20, 81102),
    ("niah_multivalue", 16384, 20, 81202),
    ("niah_multikey_2", 16384, 20, 81252),
    ("vt", 8192, 20, 81301),
    ("vt", 16384, 20, 81302),
    ("fwe", 8192, 20, 81501),
    ("fwe", 16384, 20, 81502),
    ("niah_multikey_1", 32768, 10, 82101),
    ("niah_multiquery", 32768, 10, 82201),
    ("niah_multikey_3", 32768, 10, 82301),
    ("vt", 32768, 10, 82401),
    ("niah_multikey_1", 65536, 5, 83101),
    ("niah_multiquery", 65536, 5, 83201),
]


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256(value: str | bytes) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def render_prompt(tokenizer, row: dict) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": row["input"]}],
        tokenize=False,
        add_generation_prompt=True,
    ) + row.get("answer_prefix", "")


def main() -> None:
    from transformers import AutoTokenizer

    sys.path.insert(0, str(ROOT / "bench"))
    from bonsai_bench.ruler import read_jsonl, verify_upstream, write_jsonl

    provenance = verify_upstream(UPSTREAM)
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_SNAPSHOT, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    spec = importlib.util.spec_from_file_location(
        "_ruler_constants", UPSTREAM / "scripts/data/synthetic/constants.py"
    )
    const_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(const_mod)
    yaml_cfg = yaml.safe_load((UPSTREAM / "scripts/synthetic.yaml").read_text())

    probe = {"input": "Context probe.", "answer_prefix": " Answer:"}
    plain = probe["input"] + probe["answer_prefix"]
    overhead = max(
        0,
        len(tokenizer.encode(render_prompt(tokenizer, probe), add_special_tokens=False))
        - len(tokenizer.encode(plain, add_special_tokens=False)),
    ) + 16

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index = {"model": MODEL, "model_revision": MODEL_REVISION, "upstream": provenance, "cells": []}
    for task, ctx, count, seed in STRESS_CELLS:
        manifest = OUT_DIR / f"{ctx}-{task}.jsonl"
        if manifest.exists():
            rows = read_jsonl(manifest)
            if len(rows) == count:
                print(f"SKIP existing {manifest} ({count} samples)", flush=True)
                index["cells"].append({"task": task, "context_tokens": ctx, "count": count,
                                       "path": str(manifest.relative_to(ROOT)),
                                       "sha256": sha256(manifest.read_bytes())})
                continue
        task_cfg = yaml_cfg[task]
        family = task_cfg["task"]
        consts = const_mod.TASKS[family]
        budget = max(int(consts["tokens_to_generate"]), 64)
        raw_dir = OUT_DIR / "official" / str(ctx)
        raw_dir.mkdir(parents=True, exist_ok=True)
        script = UPSTREAM / "scripts/data/synthetic" / TASK_SCRIPT[family]
        argv = [
            sys.executable,
            str(script),
            "--save_dir", str(raw_dir),
            "--save_name", task,
            "--subset", "validation",
            "--tokenizer_path", str(TOKENIZER_SNAPSHOT),
            "--tokenizer_type", "hf",
            "--max_seq_length", str(ctx - overhead),
            "--tokens_to_generate", str(budget),
            "--num_samples", str(count),
            "--random_seed", str(seed),
            "--template", consts["template"] + consts["answer_prefix"],
        ]
        for k, v in task_cfg["args"].items():
            argv.extend([f"--{k}", str(v)])
        subprocess.run(argv, check=True, env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        raw_file = raw_dir / task / "validation.jsonl"
        raw_rows = read_jsonl(raw_file)
        imported = []
        for row in raw_rows:
            prompt = render_prompt(tokenizer, row)
            ids = tokenizer(prompt, add_special_tokens=False, truncation=False)["input_ids"]
            if len(ids) + budget > ctx:
                raise ValueError(f"{task}@{ctx} idx {row['index']} length {len(ids)}+{budget} > {ctx}")
            outputs = row["outputs"]
            if isinstance(outputs, str):
                outputs = [outputs]
            sid = f"stress/{task}/{ctx}/{seed}/{row['index']:04d}"
            imported.append({
                "schema_version": "bonsai.ruler.stress.v1",
                "sample_id": sid,
                "task": task,
                "family": family,
                "context_tokens": ctx,
                "split": "stress",
                "seed": seed,
                "index": row["index"],
                "outputs": outputs,
                "prompt": prompt,
                "input_ids": ids,
                "input_length": len(ids),
                "max_new_tokens": budget,
                "model": MODEL,
                "model_revision": MODEL_REVISION,
                "hashes": {
                    "prompt_sha256": sha256(prompt),
                    "input_ids_sha256": sha256(canonical(ids)),
                },
            })
        write_jsonl(manifest, imported)
        print(f"GENERATED {manifest} ({len(imported)} samples, lens={min(r['input_length'] for r in imported)}..{max(r['input_length'] for r in imported)})", flush=True)
        index["cells"].append({"task": task, "context_tokens": ctx, "count": len(imported),
                               "path": str(manifest.relative_to(ROOT)),
                               "sha256": sha256(manifest.read_bytes())})
    (OUT_DIR / "stress_index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"DONE: {sum(c['count'] for c in index['cells'])} stress prompts indexed.", flush=True)


if __name__ == "__main__":
    main()

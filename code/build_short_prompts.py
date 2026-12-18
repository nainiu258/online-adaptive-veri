"""Build short, distinct LongBench-v2 prompts for high-concurrency tests."""

import argparse
import json

from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

SRC = "/data/workspace/chenpengfei/dspark_longbench/data/prompts.jsonl"
OUT = "/data/workspace/chenpengfei/dspark_longbench/data/short_prompts.jsonl"
TARGETS = [1800, 2400, 3000, 3600]


def build(tok, text, target):
    head, rest = text.split("<text>\n", 1)
    ctx, tail = rest.split("\n</text>", 1)
    lo, hi = 0, len(ctx)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        prompt = head + "<text>\n" + ctx[:mid] + "\n</text>" + tail
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if len(ids) <= target:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    prompt = head + "<text>\n" + ctx[:best] + "\n</text>" + tail
    ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/hf_models/Qwen3-8B")
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    with open(SRC) as source:
        rows = [json.loads(line) for line in source]
    out = []
    for r in rows:
        for target in TARGETS:
            ids = build(tok, r["prompt"], target)
            out.append(
                {
                    "id": f"{r['id']}-{target}",
                    "src_id": r["id"],
                    "domain": r["domain"],
                    "target_tokens": target,
                    "prompt_tokens": len(ids),
                    "prompt_token_ids": ids,
                }
            )
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    lens = [r["prompt_tokens"] for r in out]
    print(
        f"wrote {len(out)} prompts, tokens {min(lens)}..{max(lens)}, "
        f"mean {sum(lens) / len(lens):.0f}"
    )


if __name__ == "__main__":
    main()

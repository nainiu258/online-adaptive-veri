"""Build a LongBench-v2 prompt subset that fits a fixed token budget."""

import argparse
import json
import multiprocessing
import random
import statistics

from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

_WORKER_TOK = None


def _init_worker(tokenizer: str) -> None:
    global _WORKER_TOK
    _WORKER_TOK = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)


def _count_tokens(text: str) -> int:
    return len(_WORKER_TOK(text, add_special_tokens=False)["input_ids"])

TEMPLATE = """Please read the following text and answer the question below.

<text>
{context}
</text>

{question}
A. {choice_A}
B. {choice_B}
C. {choice_C}
D. {choice_D}

Format your response as follows: "Therefore, the correct answer is (insert answer here)"."""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/workspace/chenpengfei/datasets/LongBench-v2/data.json")
    ap.add_argument("--tokenizer", default="/data/hf_models/Qwen3-8B")
    ap.add_argument("--out", default="/data/workspace/chenpengfei/dspark_longbench/data/prompts.jsonl")
    ap.add_argument("--num-samples", type=int, default=30)
    ap.add_argument("--min-context-tokens", type=int, default=4000)
    ap.add_argument("--max-context-tokens", type=int, default=39000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.data) as f:
        data = json.load(f)
    print(f"total samples: {len(data)}")

    from collections import Counter

    print("domains:", Counter(d["domain"] for d in data))
    print("lengths:", Counter(d["length"] for d in data))
    print("difficulty:", Counter(d["difficulty"] for d in data))
    char_lens = sorted(len(d["context"]) for d in data)
    print(
        "context chars: min/median/p90/p99/max =",
        char_lens[0],
        statistics.median(char_lens),
        char_lens[int(0.9 * len(char_lens))],
        char_lens[int(0.99 * len(char_lens))],
        char_lens[-1],
    )

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(
        32, initializer=_init_worker, initargs=(args.tokenizer,)
    ) as pool:
        counts = pool.map(_count_tokens, [d["context"] for d in data], chunksize=8)

    by_domain = {}
    for d, n_tok in zip(data, counts):
        d["context_tokens"] = n_tok
        if args.min_context_tokens <= n_tok <= args.max_context_tokens:
            by_domain.setdefault(d["domain"], []).append(d)

    print("fitting candidates per domain:", {k: len(v) for k, v in by_domain.items()})
    domains = sorted(by_domain)
    rng = random.Random(args.seed)
    for v in by_domain.values():
        rng.shuffle(v)
        v.sort(key=lambda x: x["context_tokens"])

    # Round-robin across domains, sampling across the token-length range.
    chosen = []
    idx = {k: 0 for k in domains}
    while len(chosen) < args.num_samples and any(idx[k] < len(by_domain[k]) for k in domains):
        for dom in domains:
            if len(chosen) >= args.num_samples:
                break
            if idx[dom] < len(by_domain[dom]):
                chosen.append(by_domain[dom][idx[dom]])
                idx[dom] += 1

    rows = []
    for d in chosen:
        context = d["context"]
        prompt = TEMPLATE.format(**d)
        messages = [{"role": "user", "content": prompt}]
        ids = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        rows.append(
            {
                "id": d["_id"],
                "domain": d["domain"],
                "sub_domain": d["sub_domain"],
                "difficulty": d["difficulty"],
                "length": d["length"],
                "answer": d["answer"],
                "context_tokens": d["context_tokens"],
                "prompt_tokens": len(ids),
                "prompt_token_ids": ids,
                "prompt": prompt,
            }
        )

    rows.sort(key=lambda r: r["prompt_tokens"])
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nwrote {len(rows)} prompts to {args.out}")
    print(
        "prompt tokens: min/median/max =",
        rows[0]["prompt_tokens"],
        statistics.median(r["prompt_tokens"] for r in rows),
        rows[-1]["prompt_tokens"],
    )
    print("domains:", Counter(r["domain"] for r in rows))
    for r in rows:
        print(f"  {r['id']:<28} {r['domain']:<22} {r['length']:<7} ctx={r['context_tokens']:<6} prompt={r['prompt_tokens']}")


if __name__ == "__main__":
    main()

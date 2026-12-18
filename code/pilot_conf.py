"""Pilot: capture DSpark confidence-head outputs step by step."""

import inspect
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch
from vllm import LLM, SamplingParams
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

TARGET = "/data/hf_models/Qwen3-8B"
DRAFT = "/data/hf_models/dspark_qwen3_8b_block7"

RECORDS = []
_orig = DSparkSpeculator.propose
_sig = inspect.signature(_orig)


def _propose(self, *args, **kwargs):
    a = _sig.bind(self, *args, **kwargs).arguments
    dummy = bool(a.get("dummy_run", False) or a.get("is_profile", False))
    out = _orig(self, *args, **kwargs)
    if dummy:
        return out
    ib = a["input_batch"]
    n = ib.num_reqs
    RECORDS.append(
        {
            "num_reqs": n,
            "num_tokens": int(ib.num_tokens),
            "has_prefill": bool(ib.has_prefill),
            "num_draft_per_req": None
            if ib.num_draft_tokens_per_req is None
            else ib.num_draft_tokens_per_req.tolist(),
            "num_spec": a.get("num_speculative_tokens"),
            "num_sampled": a["num_sampled"][:n].float().cpu().tolist(),
            "num_rejected": a["num_rejected"][:n].float().cpu().tolist(),
            "idx": ib.idx_mapping[:n].cpu().tolist(),
            "use_conf": self.use_confidence_head,
            "conf": self.draft_token_confidence_probs[:n].float().cpu().tolist(),
            "drafts": self.draft_tokens[:n].cpu().tolist(),
        }
    )
    return out


DSparkSpeculator.propose = _propose

llm = LLM(
    model=TARGET,
    max_model_len=8192,
    max_num_batched_tokens=2048,
    max_num_seqs=1,
    gpu_memory_utilization=0.6,
    per_request_spec_decode_metrics="detailed",
    speculative_config={
        "model": DRAFT,
        "method": "dspark",
        "num_speculative_tokens": 7,
        "enable_adaptive_verification": True,
    },
)

filler = "The quick brown fox jumps over the lazy dog. " * 700
prompt = filler + "\n\nSummarize the text above in one sentence."
sp = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
RECORDS.clear()
outs = llm.generate([prompt], sp, use_tqdm=False)
o = outs[0].outputs[0]
print("TEXT:", repr(o.text[:120]))
m = o.spec_decode_metrics
print("METRICS:", m)
print(f"\n{len(RECORDS)} propose records")
for i, r in enumerate(RECORDS):
    conf = r["conf"][0] if r["conf"] else []
    print(
        f"[{i:02d}] tokens={r['num_tokens']:<6} prefill={r['has_prefill']} "
        f"draft_per_req={r['num_draft_per_req']} spec={r['num_spec']} "
        f"ns={r['num_sampled'][0]:<4.0f} nr={r['num_rejected'][0]:<4.0f} "
        f"idx={r['idx']} use_conf={r['use_conf']} "
        f"conf={[round(c, 3) for c in conf]}"
    )
print("\nper_step_accepted:", m.per_step_accepted)
print("per_step_drafted :", m.per_step_drafted)
print("per_step_verified:", m.per_step_verified)

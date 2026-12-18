"""Trace from the DSpark draft phase through the end of the next decode step.

Window: starts at the draft `propose()` at the end of a full-batch decode step,
captures the inter-step scheduling (budget selection, admission, confidence
publishing), then the target verify step (target forward, sampling, draft
propose), and stops when that decode step's execute_model returns.
"""

import json
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch
from vllm import LLM, SamplingParams
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
)
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

TARGET = "/data/hf_models/Qwen3-8B"
DRAFT = "/data/hf_models/dspark_qwen3_8b_block7"
PROMPTS = "/data/workspace/chenpengfei/dspark_longbench/data/short_prompts.jsonl"
OUT = "/data/workspace/chenpengfei/dspark_longbench/results/trace_draft_to_step_end.json"
META = "/data/workspace/chenpengfei/dspark_longbench/results/trace_draft_to_step_end.meta.json"

STATE = {
    "steps": 0,
    "armed": False,
    "started": False,
    "stop_next": False,
    "trigger_meta": None,
    "prof": None,
}


def _install_annotations() -> None:
    for name in ("get_num_tokens", "reallocate_drafts", "record_confidences"):
        orig = getattr(AdaptiveVerificationManager, name)

        def make(orig, name):
            def wrapped(self, *args, **kwargs):
                with torch.profiler.record_function(name):
                    return orig(self, *args, **kwargs)

            return wrapped

        setattr(AdaptiveVerificationManager, name, make(orig, name))


def _install_propose_profiler() -> None:
    orig = DSparkSpeculator.propose

    def propose(self, *args, **kwargs):
        if STATE["started"] or STATE["stop_next"]:
            with torch.profiler.record_function("draft_propose"):
                return orig(self, *args, **kwargs)
        if not STATE["armed"]:
            with torch.profiler.record_function("draft_propose"):
                return orig(self, *args, **kwargs)

        prof = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=False,
            with_stack=True,
            profile_memory=False,
        )
        prof.start()
        STATE["prof"] = prof
        STATE["started"] = True
        STATE["stop_next"] = True
        with torch.profiler.record_function("draft_propose"):
            return orig(self, *args, **kwargs)

    DSparkSpeculator.propose = propose


def _install_step_profiler() -> None:
    orig = GPUModelRunner.execute_model

    def execute_model(self, scheduler_output, *args, **kwargs):
        n_req = len(scheduler_output.num_scheduled_tokens)
        max_tok = max(scheduler_output.num_scheduled_tokens.values(), default=0)
        total = scheduler_output.total_num_scheduled_tokens
        n_spec = len(scheduler_output.scheduled_spec_decode_tokens)
        is_full_decode = (
            n_req >= 200 and max_tok <= 8 and total >= 1500 and n_spec >= 200
        )
        is_trigger = is_full_decode and not STATE["started"]
        if is_trigger:
            STATE["armed"] = True
            STATE["trigger_meta"] = {
                "engine_step": STATE["steps"] + 1,
                "num_reqs": n_req,
                "total_scheduled_tokens": total,
                "max_tokens_per_req": max_tok,
                "num_reqs_with_spec_tokens": n_spec,
            }

        with torch.profiler.record_function("execute_model"):
            out = orig(self, scheduler_output, *args, **kwargs)

        if STATE["armed"] and not is_trigger:
            STATE["armed"] = False
        if STATE["started"] and STATE["stop_next"] and not is_trigger:
            torch.cuda.synchronize()
            prof = STATE["prof"]
            prof.stop()
            prof.export_chrome_trace(OUT)
            STATE["stop_next"] = False
            print(f"wrote {OUT}", flush=True)
        STATE["steps"] += 1
        return out

    GPUModelRunner.execute_model = execute_model


def main():
    rows = [json.loads(line) for line in open(PROMPTS)]
    reqs = [
        {"prompt_token_ids": rows[i % len(rows)]["prompt_token_ids"]}
        for i in range(256)
    ]
    llm = LLM(
        model=TARGET,
        max_model_len=4096,
        max_num_batched_tokens=8192,
        max_num_seqs=256,
        gpu_memory_utilization=0.9,
        kv_cache_dtype="fp8",
        per_request_spec_decode_metrics="detailed",
        speculative_config={
            "model": DRAFT,
            "method": "dspark",
            "num_speculative_tokens": 7,
            "enable_adaptive_verification": True,
        },
    )
    _install_annotations()
    _install_propose_profiler()
    _install_step_profiler()
    sp = SamplingParams(temperature=0.0, max_tokens=200, ignore_eos=True)
    llm.generate(reqs, sp, use_tqdm=False)
    if STATE["trigger_meta"] is not None:
        with open(META, "w") as f:
            json.dump(STATE["trigger_meta"], f, indent=2)
        print("meta:", STATE["trigger_meta"])
        print("trace size MB:", round(os.path.getsize(OUT) / 1e6, 1))
    else:
        print("ERROR: no trigger step")


if __name__ == "__main__":
    main()

"""Capture warmed DSpark decode iterations for local Perfetto inspection."""

import argparse
import functools
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import run_concurrency as benchmark
import torch

from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
)
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

STATE = {
    "armed": False,
    "active": False,
    "done": False,
    "profiler": None,
    "step_range": None,
    "steps": [],
    "num_runs": 0,
}


def annotate(owner, name, label):
    original = getattr(owner, name)

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        context = (
            torch.profiler.record_function(label) if STATE["active"] else nullcontext()
        )
        with context:
            return original(*args, **kwargs)

    setattr(owner, name, wrapped)


def install_profiler(args):
    for name, label in [
        ("get_num_tokens", "dspark/budget_cpu"),
        ("reallocate_drafts", "dspark/admission_floor"),
        ("record_confidences", "dspark/confidence_record"),
    ]:
        annotate(AdaptiveVerificationManager, name, label)
    annotate(DSparkSpeculator, "propose", "dspark/draft_proposal")
    annotate(GPUModelRunner, "sample", "dspark/target_sampling")
    if benchmark.CALIBRATOR is not None:
        annotate(benchmark.CALIBRATOR, "update_fused", "dspark/calibration_update")
        annotate(benchmark.CALIBRATOR, "publish_fused", "dspark/calibration_publish")

    graph_orig = CudaGraphManager.run_fullgraph

    @functools.wraps(graph_orig)
    def run_fullgraph(self, desc):
        context = (
            torch.profiler.record_function(
                f"dspark/target_FULL padded_tokens={desc.num_tokens}"
            )
            if STATE["active"] and self.varlen_decode
            else nullcontext()
        )
        with context:
            return graph_orig(self, desc)

    CudaGraphManager.run_fullgraph = run_fullgraph
    execute_orig = GPUModelRunner.execute_model
    sample_orig = GPUModelRunner.sample_tokens

    @functools.wraps(execute_orig)
    def execute_model(self, scheduler_output, *positional, **kwargs):
        scheduled = scheduler_output.num_scheduled_tokens
        req_ids = list(scheduled)
        states = self.req_states
        has_existing_slots = all(r in states.req_id_to_index for r in req_ids)
        pure_decode = False
        if req_ids and has_existing_slots:
            slots = [states.req_id_to_index[r] for r in req_ids]
            pure_decode = bool(
                (
                    states.num_computed_prefill_tokens[slots]
                    >= states.prefill_len.np[slots]
                ).all()
            )
        trigger = (
            STATE["armed"]
            and not STATE["done"]
            and not STATE["active"]
            and len(req_ids) == args.requests
            and bool(scheduler_output.scheduled_spec_decode_tokens)
            and not kwargs.get("dummy_run", False)
        )
        if STATE["armed"] and not STATE["active"] and not trigger:
            STATE["skip_count"] = STATE.get("skip_count", 0) + 1
            if STATE["skip_count"] <= 3:
                spec = bool(scheduler_output.scheduled_spec_decode_tokens)
                print(
                    f"profiler skip: reqs={len(req_ids)} "
                    f"slots={has_existing_slots} spec={spec}",
                    flush=True,
                )
        if trigger:
            torch.cuda.synchronize()
            profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=args.record_shapes,
                with_stack=args.with_stack,
                profile_memory=False,
                experimental_config=torch.profiler._ExperimentalConfig(
                    enable_cuda_sync_events=True
                ),
            )
            profiler.start()
            STATE["profiler"] = profiler
            STATE["active"] = True
        if STATE["active"]:
            record = {
                "trace_step": len(STATE["steps"]),
                "num_reqs": len(req_ids),
                "pure_decode": pure_decode,
                "scheduled_tokens_before_budget": (
                    scheduler_output.total_num_scheduled_tokens
                ),
            }
            STATE["steps"].append(record)
            context = torch.profiler.record_function(
                f"dspark/decode_step={record['trace_step']} reqs={len(req_ids)}"
            )
            context.__enter__()
            STATE["step_range"] = context
        return execute_orig(self, scheduler_output, *positional, **kwargs)

    @functools.wraps(sample_orig)
    def sample_tokens(self, *positional, **kwargs):
        if STATE["active"]:
            batch = self.execute_model_state.input_batch
            desc = self.cudagraph_manager._experiment_desc
            STATE["steps"][-1].update(
                target_tokens=batch.num_tokens,
                padded_target_tokens=desc.num_tokens,
                graph_mode=desc.cg_mode.name,
                context_mean=float(batch.num_computed_tokens_np.mean()),
            )
        result = sample_orig(self, *positional, **kwargs)
        if STATE["active"]:
            STATE["step_range"].__exit__(None, None, None)
            STATE["step_range"] = None
            if len(STATE["steps"]) == args.trace_steps:
                with torch.profiler.record_function("dspark/final_capture_flush"):
                    torch.cuda.synchronize()
                STATE["profiler"].stop()
                STATE["active"] = False
                STATE["done"] = True
        return result

    GPUModelRunner.execute_model = execute_model
    GPUModelRunner.sample_tokens = sample_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-out", required=True)
    parser.add_argument("--trace-steps", type=int, default=10)
    parser.add_argument("--record-shapes", action="store_true")
    parser.add_argument("--with-stack", action="store_true")
    args, benchmark_args = parser.parse_known_args()
    if args.trace_steps <= 0:
        parser.error("--trace-steps must be positive")
    if "--num-reqs" not in benchmark_args:
        parser.error("pass --num-reqs through to the benchmark (e.g. --num-reqs 128)")
    args.requests = int(benchmark_args[benchmark_args.index("--num-reqs") + 1])
    trace_path = Path(args.trace_out).resolve()
    if trace_path.exists():
        parser.error("trace output already exists; choose a new path")

    counter_orig = benchmark._install_step_counter

    def install_counter():
        counter_orig()
        install_profiler(args)

    benchmark._install_step_counter = install_counter
    run_orig = benchmark._run

    def run(*positional, **kwargs):
        result = run_orig(*positional, **kwargs)
        STATE["num_runs"] += 1
        if STATE["num_runs"] == 1:
            STATE["armed"] = True
        return result

    benchmark._run = run
    sys.argv = [benchmark.__file__, *benchmark_args]
    benchmark.main()
    if not STATE["done"] or len(STATE["steps"]) != args.trace_steps:
        raise RuntimeError("requested warmed decode trace window was not captured")
    STATE["profiler"].export_chrome_trace(str(trace_path))
    meta = {
        "trace": trace_path.name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "benchmark_args": benchmark_args,
        "warmup_generations": 1,
        "steps": STATE["steps"],
        "graph_plan": benchmark.GRAPH_PLAN,
        "scope": (
            "Warmed pure-decode iterations, CPU+CUDA activity including target, "
            "target sampling, calibration, draft proposal and inter-step scheduling. "
            "Final device flush explicitly annotated. Not a performance benchmark."
        ),
    }
    trace_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote trace {trace_path} ({trace_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

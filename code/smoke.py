import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from vllm import LLM, SamplingParams

TARGET = "/data/hf_models/Qwen3-8B"
DRAFT = "/data/hf_models/dspark_qwen3_8b_block7"

llm = LLM(
    model=TARGET,
    max_model_len=4096,
    max_num_seqs=1,
    gpu_memory_utilization=0.55,
    enforce_eager=True,
    per_request_spec_decode_metrics="detailed",
    speculative_config={
        "model": DRAFT,
        "method": "dspark",
        "num_speculative_tokens": 7,
    },
)

sp = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
outs = llm.generate(["The capital of France is"], sp, use_tqdm=False)
o = outs[0].outputs[0]
print("TEXT:", repr(o.text))
print("METRICS:", o.spec_decode_metrics)

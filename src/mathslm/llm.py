import os

import torch
from vllm import LLM, SamplingParams

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "qwen3": "Qwen/Qwen3-4B",
}

os.environ.setdefault("VLLM_USE_V1", "0")


class ChatLLM:
    def __init__(self, model):
        self.name = MODELS.get(model, model)
        self.qwen = "qwen" in self.name.lower()
        self.llm = LLM(
            self.name,
            dtype="float16" if self.qwen else "float32",
            tensor_parallel_size=torch.cuda.device_count(),
            max_model_len=4096,
            gpu_memory_utilization=0.9,
            seed=0,
            **({} if self.qwen else {"limit_mm_per_prompt": {"image": 0}}),
        )
        self.tok = self.llm.get_tokenizer()

    def generate(self, convs, n=1, temperature=0.0, max_tokens=1024):
        extra = {"enable_thinking": False} if self.qwen else {}
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **extra) for c in convs]
        params = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens, seed=0)
        return [[o.text for o in out.outputs] for out in self.llm.generate(prompts, params)]

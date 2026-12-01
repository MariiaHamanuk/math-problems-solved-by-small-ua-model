import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "qwen3": "Qwen/Qwen3-4B",
}


class ChatLLM:
    def __init__(self, model):
        self.name = MODELS.get(model, model)
        self.qwen = "qwen" in self.name.lower()
        self.batch_size = 64 if self.qwen else 16
        self.tok = AutoTokenizer.from_pretrained(self.name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.name, dtype=torch.float16 if self.qwen else torch.bfloat16, device_map="auto").eval()

    def _generate(self, prompts, n, **kw):
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        gen = self.model.generate(**enc, num_return_sequences=n, pad_token_id=self.tok.pad_token_id, **kw)
        texts = self.tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        return [texts[j * n:(j + 1) * n] for j in range(len(prompts))]

    @torch.inference_mode()
    def generate(self, convs, n=1, temperature=0.0, max_tokens=1024):
        extra = {"enable_thinking": False} if self.qwen else {}
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **extra) for c in convs]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [None] * len(prompts)
        torch.manual_seed(0)
        bar, b, bs = tqdm(total=len(order)), 0, self.batch_size
        while b < len(order):
            step = max(1, bs // n)
            idx = order[b:b + step]
            try:
                texts = self._generate([prompts[i] for i in idx], n, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                       temperature=temperature or None, top_p=None, top_k=None)
            except torch.OutOfMemoryError:
                if step == 1:
                    raise
                bs //= 2
                torch.cuda.empty_cache()
                continue
            for i, t in zip(idx, texts):
                out[i] = t
            b += step
            bar.update(step)
        return out

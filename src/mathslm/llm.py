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
        self.batch_size = 64 if self.qwen else 32
        self.tok = AutoTokenizer.from_pretrained(self.name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.name, torch_dtype=torch.float16 if self.qwen else torch.float32, device_map="auto").eval()

    @torch.inference_mode()
    def generate(self, convs, n=1, temperature=0.0, max_tokens=1024):
        extra = {"enable_thinking": False} if self.qwen else {}
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **extra) for c in convs]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [None] * len(prompts)
        step = max(1, self.batch_size // n)
        torch.manual_seed(0)
        for b in tqdm(range(0, len(order), step)):
            idx = order[b:b + step]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            gen = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                      temperature=temperature or None, top_p=None, top_k=None,
                                      num_return_sequences=n, pad_token_id=self.tok.pad_token_id)
            texts = self.tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
            for j, i in enumerate(idx):
                out[i] = texts[j * n:(j + 1) * n]
        return out

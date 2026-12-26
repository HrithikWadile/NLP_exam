"""Writes explanations with a small open language model (Qwen2.5-0.5B-Instruct, Apache 2.0) that runs on the CPU.

It only sees the retrieved passages. Its sentences are NOT trusted: investigate.py gives each one to the verifier,
and sentences that fail are removed. If nothing survives, the answer quotes the sources instead."""
import torch

from .chunking import sentences

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
RULES = "Answer the question only with facts from the passages. Write one to three short sentences. Copy numbers exactly. If the passages do not answer the question, write: NOT FOUND."


class Writer:
    def __init__(self, name=MODEL, passages=3, words=220, max_new=110):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name, self.passages, self.words, self.max_new = name, passages, words, max_new
        self.tok = AutoTokenizer.from_pretrained(name); self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()

    def __call__(self, question, hits):
        text = "\n".join(f"[{i}] {h['title']}: {' '.join(h['text'].split()[:self.words])}" for i, h in enumerate(hits[:self.passages], 1))
        msg = [{"role": "system", "content": RULES}, {"role": "user", "content": f"Passages:\n{text}\n\nQuestion: {question}"}]
        ids = self.tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with torch.no_grad(): out = self.model.generate(**ids, max_new_tokens=self.max_new, do_sample=False, temperature=None, top_p=None, top_k=None)
        self.last = dict(tokens_in=int(ids["input_ids"].shape[1]), tokens_out=int(out.shape[1] - ids["input_ids"].shape[1])); answer = self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        self.last["text"] = answer
        return [] if "NOT FOUND" in answer else [s for s in sentences(answer) if len(s.split()) > 3][:3]

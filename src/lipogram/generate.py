"""Constrained generation: few-shot chat prompt + static token mask at every decoding step."""

import json
from pathlib import Path

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList,
                          NoRepeatNGramLogitsProcessor)

from lipogram.token_mask import default_allowed_special, load_or_build_mask

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


class ForbiddenTokensProcessor(LogitsProcessor):
    """Forbidden logits -> -inf. Logits processors only run on generated steps, never on the prompt."""

    def __init__(self, mask: torch.Tensor):
        self.mask = mask

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        return scores.masked_fill(self.mask.to(scores.device), float("-inf"))


class OutputNoRepeatNGram(NoRepeatNGramLogitsProcessor):
    """no_repeat_ngram_size restricted to the generated tokens, as T5's decoder sees it in Gatsby without the 'E'.
    transformers' own version also scans the prompt, which would forbid copying e-free n-grams of the source."""

    def __init__(self, ngram_size: int, prompt_len: int):
        super().__init__(ngram_size)
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        return super().__call__(input_ids[:, self.prompt_len:], scores)


def build_messages(source: str, fewshot: bool = True, prompts_dir: Path = PROMPTS_DIR) -> list[dict]:
    """Chat prompt shared by inference AND training (train_sft builds its examples from it)."""
    msgs = [{"role": "system", "content": (prompts_dir / "system.txt").read_text(encoding="utf-8").strip()}]
    shots = (prompts_dir / "fewshot.jsonl").read_text(encoding="utf-8").splitlines() if fewshot else []
    for line in shots:
        ex = json.loads(line)
        msgs += [{"role": "user", "content": ex["source"]}, {"role": "assistant", "content": ex["target"]}]
    return msgs + [{"role": "user", "content": source}]


def needs_ple_offload(load_in_4bit: bool) -> bool:
    """Gemma 4 E4B in bf16 is 14.9 GiB of weights: it does not fit a GPU under 20 GiB (e.g. a 15 GiB T4)."""
    return not load_in_4bit and torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 20 * 2**30


def gpu_except_ple(model):
    """Moves `model` (loaded in RAM) to the GPU except its per-layer embedding table (5.25 GiB for Gemma 4 E4B),
    which stays in RAM: it is a lookup, so the computation is unchanged and only the placement differs."""
    name = next((n for n, _ in model.named_modules() if n.endswith("embed_tokens_per_layer")), None)
    if name is None:
        return model.to("cuda")
    parent_name, attr = name.rsplit(".", 1)
    parent = model.get_submodule(parent_name)
    emb = parent._modules.pop(attr)
    model.to("cuda")
    parent._modules[attr] = emb
    emb.register_forward_pre_hook(lambda m, args: tuple(a.cpu() for a in args))
    emb.register_forward_hook(lambda m, args, out: out.to("cuda"))
    model.hf_device_map = {"": 0, name: "cpu"}  # also stops Trainer from moving the whole model to the GPU
    return model


def load(model_name: str, dtype: str = "auto", load_in_4bit: bool = False):
    """Returns (model, tokenizer, mask) with the mask sized to the model's logits. GPU used when available."""
    tok = AutoTokenizer.from_pretrained(model_name)
    kwargs = {"dtype": getattr(torch, dtype, dtype)}
    offload = needs_ple_offload(load_in_4bit)
    if torch.cuda.is_available() and not offload:
        kwargs["device_map"] = {"": 0}
    if load_in_4bit:  # needs bitsandbytes + CUDA (GPU env only)
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).eval()
    if offload:
        model = gpu_except_ple(model)
    return model, tok, load_or_build_mask(tok, model.config.get_text_config().vocab_size)


@torch.inference_mode()
def generate(model, tok, source: str, mask: torch.Tensor | None, n: int = 1, temperature: float = 0.7,
             top_p: float = 0.9, max_new_tokens: int = 256, repetition_penalty: float = 1.0,
             no_repeat_ngram_size: int = 0, seed: int = 0, fewshot: bool = True, num_beams: int = 1,
             no_repeat_output: int = 0) -> list[dict]:
    """n rewrites of `source`: sampled, or the n best of a deterministic beam search if num_beams > 1.
    mask=None disables the constraint (for ablations).

    repetition_penalty / no_repeat_ngram_size default off: HF applies them to the prompt too,
    which would forbid copying e-free n-grams from the source. no_repeat_output > 0 bans repeated
    n-grams within the output only, so it is compatible with that rule (decision 6).
    """
    enc = tok.apply_chat_template(build_messages(source, fewshot), add_generation_prompt=True, enable_thinking=False,
                                  return_tensors="pt", return_dict=True).to(model.device)
    # shortcut: length cap = 2x source + 32 tokens bounds the cost of degenerate loops; raise if rewrites get cut
    budget = min(max_new_tokens, 2 * len(tok(source).input_ids) + 32)
    torch.manual_seed(seed)
    if num_beams > 1:
        assert n <= num_beams, (n, num_beams)
        # no temperature/top_p: transformers warns when they accompany non-sampling decoding
        decoding = dict(do_sample=False, num_beams=num_beams)
    else:
        decoding = dict(do_sample=True, temperature=temperature, top_p=top_p)
    processors = [ForbiddenTokensProcessor(mask)] if mask is not None else []
    if no_repeat_output > 0:
        processors.append(OutputNoRepeatNGram(no_repeat_output, enc["input_ids"].shape[1]))
    out = model.generate(**enc, **decoding, max_new_tokens=budget,
                         repetition_penalty=repetition_penalty, no_repeat_ngram_size=no_repeat_ngram_size,
                         num_return_sequences=n, pad_token_id=tok.pad_token_id or tok.eos_token_id,
                         logits_processor=LogitsProcessorList(processors))
    gen = out[:, enc["input_ids"].shape[1]:]
    ends = torch.tensor(sorted(default_allowed_special(tok)), device=gen.device)
    return [{"text": tok.decode(g, skip_special_tokens=True).strip(), "truncated": not torch.isin(g, ends).any().item()}
            for g in gen]

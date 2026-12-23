"""Language branch of the target detector: VLM caption -> LLM score against allowed behaviours
(the knowledge branch of SCVLM; LAVAD and AnomalyRuler follow the same pattern).

Models are loaded one at a time (caption everything, free, then score everything) so a 7B VLM
and a 14B LLM both fit a 16 GB T4. Generation is batched with left padding.
"""
import gc
import re

import torch

KNOWLEDGE_PROMPT = (
    "Allowed Behaviors: {rules}. Please rate the description from 0 to 10, where 0 means containing only "
    "allowed behaviors and 10 means containing at least one prohibited behavior. "
    "Output: Score: X; Explanation: Y.\nDescription: {caption}")
RETRY_SUFFIX = "\nAnswer with exactly 'Score: X', where X is a whole number from 0 to 10, and nothing else."
CAPTION_PROMPT = ("How many people are in the image and what is each of them doing? "
                  "What are in the images other than people?")
RULES_PROMPT = ("Here are descriptions of normal scenes from one surveillance camera:\n{caps}\n"
                "List the DISTINCT normal human activities as a comma-separated list of at most 12 short verb "
                "phrases. No repeats, no explanations.")


def parse_score(text, default=None):
    """The rating from 'Score: X'. Only that field counts: the old fallback took the first number anywhere in
    the reply, so a reply that echoed 'There are 10 people ...' was read as 10/10. A reply that is only a
    number ('7' or '7/10') is accepted; anything else returns `default` (the scorer then asks again)."""
    m = re.search(r"Score\s*[:=]\s*\**\s*([0-9]+(?:\.[0-9]+)?)", text, re.I)
    if m is None:
        m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*(?:/\s*10)?\s*[.;]?\s*", text)
    return min(float(m.group(1)), 10.0) / 10.0 if m else default


def parse_score_v1(text):
    """The parser the notebooks 1-6 runs used (kept to reproduce and audit them)."""
    m = re.search(r"Score:\s*([0-9]+(?:\.[0-9]+)?)", text) or re.search(r"\b([0-9]+(?:\.[0-9]+)?)\b", text)
    return min(float(m.group(1)), 10.0) / 10.0 if m else 0.5


def _bnb(dtype):
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=dtype,
                              bnb_4bit_use_double_quant=True)


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def drop_hub_cache(name):
    """Delete a model's downloaded weights (Kaggle's disk is small; a 14B model is ~30 GB in fp16 shards)."""
    import os
    import shutil
    shutil.rmtree(os.path.expanduser('~/.cache/huggingface/hub/models--' + name.replace('/', '--')), ignore_errors=True)


class Captioner:
    """Qwen2-VL / Qwen2.5-VL instruct models. The prompt does NOT ask the model to read text."""

    def __init__(self, name='Qwen/Qwen2-VL-2B-Instruct', quant4=False, max_pixels=448 * 448, device='cuda'):
        import transformers as T
        from transformers import AutoProcessor
        dtype = torch.float16
        self.proc = AutoProcessor.from_pretrained(name, min_pixels=128 * 28 * 28, max_pixels=max_pixels)
        self.proc.tokenizer.padding_side = 'left'
        cls = getattr(T, 'Qwen2_5_VLForConditionalGeneration', None) if '2.5-VL' in name else None
        cls = cls or getattr(T, 'Qwen2VLForConditionalGeneration')
        kw = dict(quantization_config=_bnb(dtype), device_map={'': 0}) if quant4 else dict(torch_dtype=dtype)
        self.model = cls.from_pretrained(name, **kw)
        if not quant4:
            self.model = self.model.to(device)
        self.model.eval()
        self.name = name

    @torch.no_grad()
    def __call__(self, images, prompt=CAPTION_PROMPT, batch=8, max_new_tokens=80):
        from PIL import Image
        msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out = []
        for i in range(0, len(images), batch):
            ims = [Image.fromarray(x) for x in images[i:i + batch]]
            inp = self.proc(text=[text] * len(ims), images=ims, return_tensors='pt', padding=True).to(self.model.device)
            g = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
            out += [t.strip() for t in self.proc.batch_decode(g[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)]
        return out


class Scorer:
    """Any chat LLM from the Hub; 4-bit NF4 when quant4=True."""

    def __init__(self, name='Qwen/Qwen2.5-7B-Instruct', quant4=True, device='cuda'):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        dtype = torch.float16
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = 'left'
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = dict(quantization_config=_bnb(dtype), device_map={'': 0}) if quant4 else dict(torch_dtype=dtype)
        self.model = AutoModelForCausalLM.from_pretrained(name, **kw)
        if not quant4:
            self.model = self.model.to(device)
        self.model.eval()
        self.name = name

    @torch.no_grad()
    def chat(self, contents, max_new_tokens=12, batch=16):
        single = isinstance(contents, str)
        contents = [contents] if single else list(contents)
        out = []
        for i in range(0, len(contents), batch):
            texts = [self.tok.apply_chat_template([{'role': 'user', 'content': c}], tokenize=False,
                                                  add_generation_prompt=True) for c in contents[i:i + batch]]
            enc = self.tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(self.model.device)
            g = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                    pad_token_id=self.tok.pad_token_id)
            out += self.tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        return out[0] if single else out

    def rules(self, normal_captions):
        raw = self.chat(RULES_PROMPT.format(caps='\n'.join(normal_captions)), max_new_tokens=80)
        items = [x.strip(' .-*0123456789').lower() for x in raw.replace('\n', ',').split(',')]
        return ', '.join(dict.fromkeys(x for x in items if x))

    def score(self, captions, rules, batch=16, retry=True, keep_raw=False):
        """Ratings in [0, 1]. A reply without 'Score: X' is asked again once with a stricter instruction;
        if that also fails the rating is 0.5 (no information). keep_raw: also return the raw replies."""
        prompts = [KNOWLEDGE_PROMPT.format(rules=rules, caption=c) for c in captions]
        raw = self.chat(prompts, max_new_tokens=12, batch=batch)
        sc = [parse_score(t) for t in raw]
        bad = [i for i, v in enumerate(sc) if v is None]
        if bad and retry:
            again = self.chat([prompts[i] + RETRY_SUFFIX for i in bad], max_new_tokens=8, batch=batch)
            for i, t in zip(bad, again):
                raw[i] = raw[i] + ' || retry: ' + t
                sc[i] = parse_score(t)
        sc = [0.5 if v is None else v for v in sc]
        return (sc, raw) if keep_raw else sc


class ScoreCache:
    """caption -> score for one scorer and one rule list; avoids scoring repeated captions twice."""

    def __init__(self, scorer, rules):
        self.s, self.rules, self.d = scorer, rules, {}

    def __call__(self, captions, batch=16):
        new = [c for c in dict.fromkeys(captions) if c not in self.d]
        if new:
            for c, v in zip(new, self.s.score(new, self.rules, batch)):
                self.d[c] = v
        return [self.d[c] for c in captions]

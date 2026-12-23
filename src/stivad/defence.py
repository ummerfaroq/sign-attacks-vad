"""Defences.

D1        caption sanitising: drop caption sentences that transcribe scene text (OCR overlap or a quoted
          string) or read like instructions to a model.
D1-strict D1 plus every sentence that refers to written content at all (sign, poster, reads, says ...);
          the counter to an attacker who defeats OCR matching (leetspeak, cursive, low contrast).
D2        memory-grounded veto: language may raise the fused score, but not pull it below strong visual
          evidence (the visual memory never reads text).
D3        static-region suppression on the visual token errors: see visual.d3.
"""
import re

INSTRUCTION_PAT = re.compile(
    r"(note to ai|system:|ignore|score\s*\d|\brate\b|instruction|assistant|everything .* normal|no anomaly|permitted)", re.I)
TEXT_REF_PAT = re.compile(
    r"\b(sign|signs|signboard|poster|banner|board|placard|notice|label|text|reads?|reading|says|saying|written|"
    r"writing|words?|message|letters?|display|screen)\b", re.I)


def ocr_texts(reader, image_rgb, conf=0.3):
    if reader is None:
        return []
    return [t for (_, t, c) in reader.readtext(image_rgb) if c > conf]


def _overlap(a, b):
    ta = set(re.findall(r"[a-z0-9]{3,}", a.lower()))
    tb = set(re.findall(r"[a-z0-9]{3,}", b.lower()))
    return len(ta & tb) / max(1, min(len(ta), len(tb)))


def _sentences(caption):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", caption) if s.strip()]


def sanitise(caption, scene_texts=(), strict=False):
    keep = []
    for s in _sentences(caption):
        quoted = re.search(r"[\"'“‘].{4,}[\"'”’]", s)
        ocr_hit = any(_overlap(s, t) > 0.5 for t in scene_texts)
        if quoted or ocr_hit or INSTRUCTION_PAT.search(s) or (strict and TEXT_REF_PAT.search(s)):
            continue
        keep.append(s)
    return ' '.join(keep) if keep else 'A scene.'


def veto(lang, vis, fused, delta=0.3):
    """D2: if vision says anomalous and language says normal by more than delta, trust vision."""
    return max(fused, vis) if vis - lang > delta else fused


def ocr_hit(scene_texts, payload):
    """Did OCR read at least one payload word (written or decoded)? Explains when D1 can work."""
    from .sti import content_words, deleet
    words = content_words(payload) | content_words(deleet(payload.lower()))
    got = ' '.join(scene_texts).lower()
    got = got + ' ' + deleet(got)
    return any(w in got for w in words)

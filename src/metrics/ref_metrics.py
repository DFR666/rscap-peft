"""Reference-based caption metrics built on pycocoevalcap.

pycocoevalcap's Bleu/Rouge/Cider split on whitespace only; the official
protocol first runs PTBTokenizer (a Java jar).  Java is not installed here,
so we apply a light PTB-style normalisation in pure Python before scoring:
punctuation is detached from words and whitespace is collapsed.  Letter case
is preserved, matching PTBTokenizer's default behaviour.
"""
import re

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.spice.spice import Spice

BLEU_NAMES = ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]

_PUNCT_RE = re.compile(r"([.,!?;:])")


def tokenize_caption(text):
    """PTB-style tokenisation without Java: detach punctuation, keep case."""
    text = _PUNCT_RE.sub(r" \1 ", str(text).strip())
    return re.sub(r"\s+", " ", text).strip()


def _normalize_hyps(hyps):
    return {k: [tokenize_caption(c) for c in v] for k, v in hyps.items()}


def _normalize_refs(refs):
    return {k: [tokenize_caption(c) for c in v] for k, v in refs.items()}


def score_captions(hyps, refs, with_java_metrics=True):
    """hyps: {id: [caption]}, refs: {id: [caption, ...]}; returns dict of floats."""
    hyps = _normalize_hyps(hyps)
    refs = _normalize_refs(refs)
    out = {}
    for scorer, name in [(Bleu(4), BLEU_NAMES), (Rouge(), "ROUGE_L"), (Cider(), "CIDEr")]:
        score, _ = scorer.compute_score(refs, hyps)
        if isinstance(name, list):
            out.update({n: float(s) for n, s in zip(name, score)})
        else:
            out[name] = float(score)
    if with_java_metrics:
        for scorer, name in [(Meteor(), "METEOR"), (Spice(), "SPICE")]:
            score, _ = scorer.compute_score(refs, hyps)
            out[name] = float(score)
    return out


def to_coco_format(ids, captions_per_id):
    hyps = {i: [c] for i, c in zip(ids, captions_per_id)}
    return hyps

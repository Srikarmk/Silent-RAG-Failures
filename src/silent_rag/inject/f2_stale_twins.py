"""F2, stale-document half (#11): an outdated twin of a relevant document left in the index.

The failure teams describe most: a document is updated, but the old version is never
removed, so the index holds both. The stale copy is about as similar to the question as
the current one, so it can push relevant documents down, and nothing about its vector is
wrong for its text.

We have no real outdated versions of BEIR documents, so a twin is made from the current
text by fixed edits that change its facts but leave its topic and wording alone:
- every year from 1900 to 2030 moves back five years, as in an older version;
- every other number is doubled (a 0 becomes 1), keeping its decimals;
- direction words swap with their opposite (increase/decrease, higher/lower, more/less,
  positive/negative, improved/worsened, reduced/raised and their inflections), keeping
  the first letter's case.

These are crude next to real edits, but they are deterministic, need no model, and keep
the twin a near-duplicate, which is what makes this failure hard to see. A number inside
a word or a name (IL-6, COVID-19, CD4) is left alone. HoH (Ouyang et al., ACL 2025) has
real outdated versus updated Wikipedia passages, mostly changed numbers, but on its own
questions, so it can't be used on the datasets we run.

Which documents get a twin: the documents relevant (grade >= 1) to any question of the
dataset's split, set by the runner as `qrels`, that the edits change. `severity` is the
share of those that get a twin (on NFCorpus 2,929 of the 3,128 relevant documents have
something to edit, so 0.5 adds 1,464 twins). Twins are new ids
(`stale:<doc id>`), embedded with the clean model, appended to the index and never in the
qrels, so a twin retrieved in place of the current document counts as damage. Each seed
takes one permutation, cut at the severity, so higher severities add a superset.
"""

from __future__ import annotations

import dataclasses
import re

import numpy as np

from silent_rag.inject.base import Injector, register
from silent_rag.types import RetrievalState

YEARS = (1900, 2030)
YEAR_SHIFT = -5

_PAIRS = [
    ("increase", "decrease"), ("increased", "decreased"), ("increases", "decreases"), ("increasing", "decreasing"),
    ("higher", "lower"), ("highest", "lowest"), ("more", "less"),
    ("positive", "negative"), ("positively", "negatively"),
    ("improved", "worsened"), ("improves", "worsens"), ("improve", "worsen"),
    ("reduced", "raised"), ("reduces", "raises"), ("reduce", "raise"),
]
OPPOSITE = {a: b for a, b in _PAIRS} | {b: a for a, b in _PAIRS}
_WORD = re.compile(r"\b(" + "|".join(sorted(OPPOSITE, key=len, reverse=True)) + r")\b", re.IGNORECASE)
# a number on its own, with thousands commas: not part of a word or a name (IL-6, COVID-19,
# 6-month), but both ends of a range (1999-2003) are numbers
_NUMBER = re.compile(r"(?<![\w.,])(?<![A-Za-z]-)\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w]|[.,]\d|-[A-Za-z])"
                     r"|(?<![\w.,])(?<![A-Za-z]-)\d+(?:\.\d+)?(?![\w]|[.,]\d|-[A-Za-z])")


def _number(match: re.Match) -> str:
    text = match.group(0)
    commas = "," in text
    plain = text.replace(",", "")
    if "." not in plain:
        n = int(plain)
        if YEARS[0] <= n <= YEARS[1] and len(plain) == 4 and not commas:
            return str(n + YEAR_SHIFT)
        new = 1 if n == 0 else 2 * n
        return f"{new:,}" if commas else str(new)
    decimals = len(plain.split(".")[1])
    value = float(plain)
    new = 1.0 if value == 0 else 2 * value
    return f"{new:,.{decimals}f}" if commas else f"{new:.{decimals}f}"


def _word(match: re.Match) -> str:
    word = match.group(0)
    swapped = OPPOSITE[word.lower()]
    if word.isupper() and len(word) > 1:
        return swapped.upper()
    return swapped.capitalize() if word[0].isupper() else swapped


def stale_text(text: str) -> str:
    """The outdated twin of `text`: years five back, other numbers doubled, direction words
    swapped. Returns `text` unchanged when there is nothing to edit."""
    return _WORD.sub(_word, _NUMBER.sub(_number, text))


@register
class StaleTwins(Injector):
    """Outdated twins of relevant documents, added next to the current ones.

    Needs `qrels` (set by the runner before attach()) to know which documents are relevant.
    Every added row is what the clean model makes of its text, so `re_embed` can't see it.
    """

    name = "F2_stale_twins"

    def attach(self, retriever, state: RetrievalState) -> None:
        if self.qrels is None:
            raise RuntimeError(f"{self.name}: needs the dataset's qrels; the runner sets them before attach()")
        if state.parent_ids is not None:
            raise ValueError(f"{self.name}: needs one row per document; a chunked index isn't supported")
        text_of = dict(zip(state.doc_ids, state.doc_texts))
        asked = set(state.query_ids)
        relevant = sorted({d for q, docs in self.qrels.items() if q in asked
                           for d, grade in docs.items() if grade >= 1 and d in text_of})
        twins = {d: stale_text(text_of[d]) for d in relevant}
        self.twinned = [d for d in relevant if twins[d] != text_of[d]]  # the documents the edits change
        if not self.twinned:
            raise ValueError(f"{self.name}: none of the {len(relevant)} relevant documents has a number "
                             "or direction word to edit")
        self.n_relevant = len(relevant)
        self.added_ids = [f"stale:{d}" for d in self.twinned]
        self.added_texts = [twins[d] for d in self.twinned]
        self.added_embeddings, _ = retriever.embed_texts("f2_stale_twins", self.added_ids, self.added_texts)
        if self.added_embeddings.shape[1] != state.doc_embeddings.shape[1]:
            raise ValueError(f"{self.name}: twins are {self.added_embeddings.shape[1]}-dim "
                             f"but the index is {state.doc_embeddings.shape[1]}-dim")
        self.attached_doc_ids = list(state.doc_ids)

    def apply(self, state: RetrievalState, severity: float, seed: int) -> RetrievalState:
        if not hasattr(self, "attached_doc_ids"):
            raise RuntimeError(f"{self.name}: call attach() before apply()")
        if list(state.doc_ids) != self.attached_doc_ids:
            raise ValueError(f"{self.name}: state's doc_ids don't match the state passed to attach()")
        n = round(severity * len(self.added_ids))
        rows = np.random.default_rng(seed).permutation(len(self.added_ids))[:n]
        return dataclasses.replace(
            state,
            doc_ids=list(state.doc_ids) + [self.added_ids[i] for i in rows],
            doc_texts=list(state.doc_texts) + [self.added_texts[i] for i in rows],
            doc_embeddings=np.vstack([state.doc_embeddings, self.added_embeddings[rows]]),
        )

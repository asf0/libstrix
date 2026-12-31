# SPDX-License-Identifier: GPL-3.0-only
"""Real-text chat prompts of an exact token length (profile_model.py --text-file).

Each prompt is one user turn, a slice of a corpus followed by a fixed
instruction, in the model's chat template (add_generation_prompt=True,
enable_thinking=False), so a speculative draft accepts what it would on real
requests. The corpus is any UTF-8 file (wikitext-2-raw, concatenated source
files, ...), tokenized once without special tokens.

The length is exact: the template is rendered once around a marker, the text
before and after the marker is tokenized, and `depth - (before + after)`
corpus tokens are spliced in between. The slice is cut in tokens, so its first
and last token can be part of a word. Every prompt starts at its own corpus
offset (seeded, never reused while unused ones remain), and a slice longer
than what is left of the corpus wraps to its start.
"""

import random
from pathlib import Path

DEFAULT_INSTRUCTION = "\n\nSummarize the text above in detail."
MARK = "<<STRIX_CORPUS_SLICE>>"


def chat_frame(tok, instruction: str) -> tuple[list[int], list[int]]:
    """Token ids of the templated prompt before and after the corpus slice."""
    text = tok.apply_chat_template(
        [{"role": "user", "content": MARK + instruction}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    if not isinstance(text, str) or text.count(MARK) != 1:
        raise ValueError("the chat template does not render the user message once")
    pre, post = text.split(MARK)
    return (
        list(tok.encode(pre, add_special_tokens=False)),
        list(tok.encode(post, add_special_tokens=False)),
    )


def wrap_slice(ids: list[int], start: int, n: int) -> list[int]:
    """n ids from start, cycling through ids."""
    out: list[int] = []
    pos = start % len(ids)
    while len(out) < n:
        out += ids[pos : pos + n - len(out)]
        pos = 0
    return out


class TextPrompts:
    def __init__(
        self, tok, path: str, instruction: str = DEFAULT_INSTRUCTION, seed: int = 0
    ):
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        self.ids = list(tok.encode(text, add_special_tokens=False))
        if not self.ids:
            raise ValueError(f"{path}: no tokens")
        self.pre, self.post = chat_frame(tok, instruction)
        self.rng = random.Random(seed)
        self.used: set[int] = set()

    @property
    def overhead(self) -> int:
        """Template and instruction tokens around the slice."""
        return len(self.pre) + len(self.post)

    def at(self, depth: int, offset: int) -> list[int]:
        n = depth - self.overhead
        if n < 1:
            raise ValueError(
                f"depth {depth} leaves no room for text: the template and "
                f"instruction take {self.overhead} tokens"
            )
        return self.pre + wrap_slice(self.ids, offset, n) + self.post

    def next_offset(self) -> int:
        if len(self.used) >= len(self.ids):
            self.used.clear()
        while True:
            off = self.rng.randrange(len(self.ids))
            if off not in self.used:
                self.used.add(off)
                return off

    def batch(self, n: int, depth: int) -> list[list[int]]:
        """n prompts of exactly depth tokens, each from a new offset."""
        return [self.at(depth, self.next_offset()) for _ in range(n)]

    def prefix(self, depth: int, offset: int) -> list[int]:
        """Prefix of exactly `depth` tokens (`pre + corpus`, no closing `post`),
        so priming it as a standalone request makes it a literal token prefix
        of `prefix(d, off) + suffix(n, soff)` (including for GDN/Mamba models
        that place state checkpoints at a primed request's tail)."""
        n = depth - len(self.pre)
        if n < 1:
            raise ValueError(
                f"prefix depth {depth} leaves no room for text: template prefix "
                f"takes {len(self.pre)} tokens"
            )
        return self.pre + wrap_slice(self.ids, offset, n)

    def suffix(self, length: int, offset: int) -> list[int]:
        """Uncached suffix of exactly `length` tokens (`corpus + post`),
        closing the user turn with the template instruction and generation
        header."""
        n = length - len(self.post)
        if n < 1:
            raise ValueError(
                f"suffix length {length} leaves no room for text: template suffix "
                f"takes {len(self.post)} tokens"
            )
        return wrap_slice(self.ids, offset, n) + self.post

    def disjoint_suffix(
        self, length: int, avoid_starts: list[list[int]]
    ) -> list[int]:
        """`suffix(length, offset)` from a fresh corpus offset whose leading
        tokens do not match any sequence in `avoid_starts` (preventing nested
        prefix streams or sibling tails from accidentally hitting cached blocks)."""
        probe_len = max((len(a) for a in avoid_starts), default=0)
        avoid = {tuple(a) for a in avoid_starts if a}
        for _ in range(128):
            off = self.next_offset()
            cand = self.suffix(length, off)
            if not probe_len or tuple(cand[:probe_len]) not in avoid:
                return cand
        # Fallback if corpus is tiny: mutate the first corpus token deterministically
        # so block 0 of the suffix cannot collide with any avoided continuation.
        cand = list(self.suffix(length, self.next_offset()))
        avoid_first = {a[0] for a in avoid if a}
        while cand[0] in avoid_first:
            cand[0] = (cand[0] + 1) % max(len(self.ids), 1000)
        return cand

# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only: profile_model.py's real-text prompts and recipe_spec.py."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model"))
import recipe_spec  # noqa: E402
import text_prompts  # noqa: E402

CORPUS = (
    " = Valkyria Chronicles III = \n\n Senjō no Valkyria 3 : Unrecorded Chronicles "
    "is a tactical role @-@ playing video game developed by Sega and Media.Vision "
    "for the PlayStation Portable . \n"
) * 40


class FakeTok:
    """Words are tokens; the template wraps the user turn in fixed markers."""

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def encode(self, text, add_special_tokens=True):
        return [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]

    def apply_chat_template(
        self, msgs, add_generation_prompt, enable_thinking, tokenize
    ):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return f"<bos> <user> {msgs[0]['content']} <end> <assistant>"


def corpus_file(tmp_path, text=CORPUS):
    f = tmp_path / "corpus.txt"
    f.write_text(text, encoding="utf-8")
    return str(f)


def test_wrap_slice():
    assert text_prompts.wrap_slice([1, 2, 3], 2, 7) == [3, 1, 2, 3, 1, 2, 3]
    assert text_prompts.wrap_slice([1, 2, 3], 4, 2) == [2, 3]


def test_fake_exact_length_offsets_and_wrap(tmp_path):
    tok = FakeTok()
    words = " ".join(f"w{i}" for i in range(300))  # no period: distinct slices
    tp = text_prompts.TextPrompts(
        tok, corpus_file(tmp_path, words), "\n\nSummarize it."
    )
    assert tp.overhead == 2 + 4  # <bos> <user> | Summarize it. <end> <assistant>
    n = len(tp.ids)
    batch = tp.batch(8, 3 * n)  # deeper than the corpus: wraps
    assert all(len(ids) == 3 * n for ids in batch)
    assert len({tuple(ids) for ids in batch}) == 8
    assert len(tp.used) == 8
    ids = tp.at(50, 0)
    assert ids[:2] == tok.encode("<bos> <user>")
    assert ids[-4:] == tok.encode("Summarize it. <end> <assistant>")
    assert ids[2:-4] == tp.ids[: 50 - tp.overhead]
    with pytest.raises(ValueError):
        tp.at(tp.overhead, 0)


def test_seeded(tmp_path):
    f = corpus_file(tmp_path)
    a = text_prompts.TextPrompts(FakeTok(), f)
    b = text_prompts.TextPrompts(FakeTok(), f)
    assert a.batch(4, 100) == b.batch(4, 100)
    assert a.batch(4, 100) != a.batch(4, 100)


def test_hf_tokenizer_length(tmp_path):
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen3.5-0.8B", local_files_only=True
        )
    except OSError as e:  # not in the local HF cache
        pytest.skip(f"no offline tokenizer: {e}")
    code = "def f(x):\n    return x + 1\n\n\nclass A:\n    pass\n" * 200
    for text in (CORPUS, code):
        tp = text_prompts.TextPrompts(tok, corpus_file(tmp_path, text))
        for depth in (64, 2048, 3 * len(tp.ids)):
            for ids in tp.batch(2, depth):
                assert len(ids) == depth
                s = tok.decode(ids)
                assert s.startswith("<|im_start|>user\n")
                assert "Summarize the text above in detail.<|im_end|>" in s
                assert s.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
                # Exact by construction; a canonical re-tokenization of the
                # decoded text differs only at the slice edges.
                full = tok(s, add_special_tokens=False)["input_ids"]
                assert abs(len(full) - depth) <= 4


RECIPES = sorted(
    p for p in (ROOT / "docker" / "recipes").glob("*.yaml") if p.name != "common.yaml"
)


@pytest.mark.parametrize("path", RECIPES, ids=lambda p: p.stem)
def test_recipe_spec(path):
    cfg = recipe_spec.speculative_config(path.stem)
    if "--speculative-config" not in path.read_text():
        assert cfg is None
        return
    assert json.loads(json.dumps(cfg)) == cfg
    assert isinstance(cfg["model"], str) and cfg["model"].startswith("/models/")
    assert isinstance(cfg["num_speculative_tokens"], int)
    assert cfg["num_speculative_tokens"] > 0
    if "${SPEC_TOKENS" in path.read_text():
        over = recipe_spec.speculative_config(f"{path.stem}:SPEC_TOKENS=2")
        assert over == {**cfg, "num_speculative_tokens": 2}


def test_recipe_spec_extra_keys():
    assert recipe_spec.speculative_config("qwen3.6-35b-fp8-df2") == {
        "method": "dflash",
        "model": "/models/Qwen3.6-35B-A3B-DFlash2",
        "num_speculative_tokens": 7,
        "quantization": "fp8_per_channel",
        "enable_adaptive_verification": True,
    }
    flash = recipe_spec.speculative_config("flashnext-gsq-df2.yaml")
    assert flash["attention_backend"] == "TRITON_ATTN"

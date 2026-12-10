"""Raw-text tokenization in batches: the rows and column widths the per-document call gives, the documents the map
drops itself (empty, not text, left without a token), the refusal of a split that lost every row, and the tokenizers
that keep their own call (a slow one, the gigatoken proxy, a class with its own encode)."""

import copy
import logging
import random

import pytest
from datasets import Dataset, Features, List, Value
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import TEXT_DOCUMENT_BATCH_ROWS
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading import tokenizer_backend

WORDS = ["alpha", "beta", "gamma", "delta", "kappa", "lambda", "sigma", "omega", "theta", "zeta", "rho", "tau"]
EOS = "<eos>"
MAX_LENGTH = 16
# More than two batches, so each of two workers maps a batch boundary.
DOCUMENTS = 5 * TEXT_DOCUMENT_BATCH_ROWS + 7


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _documents(count: int = DOCUMENTS) -> list[str | None]:
    """Documents under and over ``MAX_LENGTH`` tokens, with an empty and a missing one in every ten."""
    rng = random.Random(0)
    texts: list[str | None] = [" ".join(rng.choice(WORDS) for _ in range(rng.randrange(1, 40))) for _ in range(count)]
    texts[3::10] = [""] * len(texts[3::10])
    texts[8::10] = [None] * len(texts[8::10])
    return texts


@pytest.fixture(scope="module")
def tokenizer():
    """A byte-level BPE tokenizer trained here; no network."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300, special_tokens=[EOS, "<pad>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    backend.train_from_iterator([text for text in _documents() if text], trainer)
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=EOS, pad_token="<pad>")


class _ReversedTextTokenizer(PreTrainedTokenizerFast):
    """A fast tokenizer whose encode reads each text backwards, which its Rust backend alone does not."""

    def _encode_plus(self, text, *args, **kwargs):
        return super()._encode_plus(text[::-1], *args, **kwargs)


class _WordTokenizer:
    """A slow tokenizer: one id per whitespace-separated word, so a blank text has no token."""

    name_or_path = "org/word-tokenizer"
    vocab_size = 32000
    bos_token_id = None
    eos_token_id = 7
    chat_template = None

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
        ids = [10 + len(word) for word in text.split()]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _config(**knobs) -> PreprocessingConfig:
    return PreprocessingConfig(
        **{"model_name_or_path": "fake/model", "mode": "text", "max_length": MAX_LENGTH} | knobs
    )


def _per_document_rows(tokenizer, texts, *, append_eos: bool, truncate: bool) -> list[list[int]]:
    """The rows a map calling ``tokenizer`` once per document writes after its filter."""
    eos = [tokenizer.eos_token_id] if append_eos else []
    rows = []
    for text in texts:
        if not isinstance(text, str) or not text:
            continue
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        if truncate:
            ids = ids[: MAX_LENGTH - len(eos)]
        if ids + eos:
            rows.append(ids + eos)
    return rows


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("pack_sequences", [True, False])
def test_batched_rows_are_the_per_document_rows(tokenizer, pack_sequences, append_eos, num_proc):
    texts = _documents()
    expected = _per_document_rows(tokenizer, texts, append_eos=append_eos, truncate=not pack_sequences)
    longest = max(map(len, expected))
    # The corpus must exercise the cap: a packed artifact keeps the overflow, an unpacked one cuts to it.
    assert longest > MAX_LENGTH if pack_sequences else longest == MAX_LENGTH

    config = _config(pack_sequences=pack_sequences, append_eos=append_eos, num_proc=num_proc)
    tokenized = tokenize_dataset(Dataset.from_dict({"id": list(range(len(texts))), "text": texts}), tokenizer, config)

    assert tokenized.features == Features({"input_ids": List(Value("int32")), "attention_mask": List(Value("int8"))})
    assert len(tokenized) == sum(1 for text in texts if text) < len(texts)
    assert tokenized["input_ids"] == expected
    assert tokenized["attention_mask"] == [[1] * len(row) for row in expected]
    if append_eos:
        assert all(row[-1] == tokenizer.eos_token_id for row in tokenized["input_ids"])


@pytest.mark.parametrize(
    "leave",
    [
        lambda backend: backend.enable_truncation(max_length=3),
        lambda backend: backend.enable_padding(length=64),
        lambda backend: setattr(backend, "encode_special_tokens", True),
    ],
    ids=["truncating", "padding", "splitting_special_tokens"],
)
def test_a_backend_left_in_another_calls_state_encodes_as_the_plain_call(tokenizer, leave):
    """A call with ``truncation=``, ``padding=`` or ``split_special_tokens=`` leaves the Rust backend in that state."""
    tokenizer = copy.deepcopy(tokenizer)
    texts = [f"alpha {EOS} beta", *(text for text in _documents(40) if text)]
    expected = _per_document_rows(tokenizer, texts, append_eos=True, truncate=False)
    # The corpus must show each state: a special token inside a document, a row under the padded length and one over
    # the cut length.
    assert tokenizer.eos_token_id in expected[0][:-1] and min(map(len, expected)) < 64 and max(map(len, expected)) > 3
    leave(tokenizer.backend_tokenizer)

    tokenized = tokenize_dataset(
        Dataset.from_dict({"text": texts}), tokenizer, _config(pack_sequences=True, num_proc=1)
    )

    assert tokenized["input_ids"] == expected


def test_a_tokenizer_class_with_its_own_encode_keeps_it(tokenizer):
    reversing = _ReversedTextTokenizer(tokenizer_object=tokenizer.backend_tokenizer, eos_token=EOS, pad_token="<pad>")
    texts = ["alpha beta gamma", "rho tau"]
    expected, unreversed = (
        [tokenizer(text[::step], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id] for text in texts]
        for step in (-1, 1)
    )
    assert expected != unreversed

    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), reversing, _config(num_proc=1))

    assert tokenized["input_ids"] == expected


def test_the_gigatoken_proxy_encodes_every_document(tokenizer, monkeypatch):
    """The proxy hands every attribute but its call to the wrapped tokenizer, the Rust backend included."""

    class _MarkingGigatoken:
        class Tokenizer:
            def __init__(self, wrapped):
                self._wrapped = wrapped

            def as_hf(self):
                return lambda text, **kwargs: {"input_ids": [1, *self._wrapped(text, **kwargs)["input_ids"]]}

    monkeypatch.setattr(tokenizer_backend, "gigatoken", _MarkingGigatoken)
    proxy = tokenizer_backend.GigatokenTokenizerProxy(tokenizer)
    texts = ["alpha beta gamma", "rho tau"]

    tokenized = tokenize_dataset(
        Dataset.from_dict({"text": texts}), proxy, _config(tokenizer_backend="gigatoken", num_proc=1)
    )

    assert tokenized["input_ids"] == [
        [1, *tokenizer(text, add_special_tokens=False)["input_ids"], tokenizer.eos_token_id] for text in texts
    ]


@pytest.mark.parametrize(("append_eos", "kept"), [(True, [[15, 14, 7], [7], [13, 7]]), (False, [[15, 14], [13]])])
def test_a_slow_tokenizer_encodes_per_document_and_a_tokenless_row_is_dropped(append_eos, kept):
    """A blank document has text and no token: its EOS alone is a row, and without one nothing is left to keep."""
    dataset = Dataset.from_dict({"text": ["alpha beta", "   ", "", "rho"]})

    tokenized = tokenize_dataset(dataset, _WordTokenizer(), _config(append_eos=append_eos, num_proc=1))

    assert tokenized["input_ids"] == kept
    assert tokenized["attention_mask"] == [[1] * len(row) for row in kept]


def test_dropped_documents_are_reported(tokenizer, caplog):
    dataset = Dataset.from_dict({"text": ["alpha beta", "", None, "rho", "tau"]})
    with caplog.at_level(logging.INFO, logger="halo.data.pipeline.rejected_rows"):
        tokenized = tokenize_dataset(dataset, tokenizer, _config(num_proc=1))
    assert len(tokenized) == 3
    assert "Filtered out 2/5 examples (40.0%)" in caplog.text


def test_a_worker_that_drops_every_document_writes_typed_columns(tokenizer):
    """The first of two workers reads only empty documents and writes no row its columns could be inferred from."""
    kept = [text for text in _documents() if text]
    dataset = Dataset.from_dict({"text": [""] * len(kept) + kept})

    tokenized = tokenize_dataset(dataset, tokenizer, _config(pack_sequences=True, num_proc=2))

    assert tokenized["input_ids"] == _per_document_rows(tokenizer, kept, append_eos=True, truncate=False)


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("columns", [{"text": ["", None, ""]}, {"body": ["alpha beta", "rho", "tau"]}])
def test_a_split_that_lost_every_document_is_refused(tokenizer, columns, num_proc):
    """Empty documents, or a ``text_field`` naming no column."""
    refusal = r"Every example in the 'train' split was dropped during tokenization \(3 → 0\).*text_field"
    with pytest.raises(ValueError, match=refusal):
        tokenize_dataset(Dataset.from_dict(columns), tokenizer, _config(num_proc=num_proc))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

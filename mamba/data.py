"""Data for the experiments: three synthetic tasks, byte-level text, and TinyStories with a small BPE.

Every batch is a pure function of (config, split, index): train and eval draw from different seed streams, so
batch i of one split never depends on a global RNG and stop-and-resume reproduces the same data.

Task formats were compared with the papers on 2026-12-11 (REPORT.md section 6 has the full table); status of each detail:
- Selective Copying (Gu & Dao 2023, Sec. 4.1.1, App. E.1): L, vocab 16 "including the noise token", 16 tokens to memorise, 2 layers, D=64, constant lr 1e-4,
  batch 64, 400K steps are CONFIRMED. NOT STATED in the paper: where the output slots sit, whether they count in L, whether a marker token takes a vocab id.
  Ours (our choice): L includes the M output slots at the end, filled with marker id 1; noise id 0; data ids 2..vocab-1 (14 values at vocab 16).
- Induction Heads (Sec. 4.1.2, App. E.1): L=256 train, vocab 16, data generated fresh every step, fixed random validation sets per length, batch 8 are CONFIRMED.
  The exact sequence layout is NOT STATED in either paper (it comes from the H3 paper, not re-read): ours is a special token at a uniform random place,
  the model must emit its successor when the special token returns as the last token.
- MQAR-style task (after Arora et al. 2023, Zoology, App. E.1; NOT a reproduction of it): keys from the first half of the vocabulary, values from the second half, the D pairs at the start (first 2D positions) are CONFIRMED.
  DIFFERENT (ours): uniform query positions instead of a power law with alpha=0.1; n_queries <= n_pairs instead of every pair queried; the value is the target at the key position
  and is not repeated in the input; filler token for unused positions (in the paper's evaluation set of Fig. 7 only); vocabulary 65 instead of 8192; fresh data each step instead of a fixed set of 100,000.
Targets are -100 where no loss is taken (F.cross_entropy ignore_index).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

IGNORE = -100
SPLITS = {"train": 0, "eval": 1}


def rng_for(seed: int, split: str, index: int) -> np.random.Generator:
    """Independent stream for (seed, split, batch index): the split id is part of the entropy, so streams never coincide."""
    return np.random.default_rng(np.random.SeedSequence([seed, SPLITS[split], index]))


@dataclass(frozen=True)
class SelectiveCopyTask:
    seq_len: int = 256          # total length, including the M output slots
    vocab: int = 16             # 0 noise, 1 output-slot marker, 2..vocab-1 data tokens
    n_memorize: int = 16

    def __post_init__(self):
        if self.vocab < 3 or self.seq_len <= 2 * self.n_memorize:
            raise ValueError("need vocab >= 3 and seq_len > 2 * n_memorize")


@dataclass(frozen=True)
class InductionTask:
    seq_len: int = 256
    vocab: int = 16             # token vocab-1 is the special token; 0..vocab-2 are ordinary

    def __post_init__(self):
        if self.vocab < 3 or self.seq_len < 4:
            raise ValueError("need vocab >= 3 and seq_len >= 4")


@dataclass(frozen=True)
class MQARTask:
    seq_len: int = 128
    n_pairs: int = 8
    n_queries: int = 8
    n_keys: int = 32            # keys are 0..n_keys-1, values n_keys..n_keys+n_values-1, filler is the last id
    n_values: int = 32

    def __post_init__(self):
        if self.n_queries > self.n_pairs or self.n_pairs > self.n_keys:
            raise ValueError("need n_queries <= n_pairs <= n_keys")
        if self.seq_len < 2 * self.n_pairs + 2 * self.n_queries:
            raise ValueError("seq_len too short for the pairs and queries")

    @property
    def vocab(self) -> int:
        return self.n_keys + self.n_values + 1


@dataclass(frozen=True)
class ZoologyMQARTask:
    """MQAR in the format of Zoology (Arora et al. 2023): every pair is queried, and each query key is followed by its value in the input, as in the
    context, so the model answers at every query key. Query positions are drawn with a power-law preference for slots near the context, modelled on
    Zoology's generator (power parameter 0.01); the exact distribution and Zoology's vocabulary (8,192) and fixed 100,000-example training set are not
    reproduced (unconfirmed / not used). Keys 0..n_keys-1, values n_keys..n_keys+n_values-1, filler the last id."""
    seq_len: int = 64
    n_pairs: int = 4
    n_keys: int = 16
    n_values: int = 16
    power_a: float = 0.01

    def __post_init__(self):
        if self.n_pairs > self.n_keys:
            raise ValueError("need n_pairs <= n_keys")
        if self.seq_len < 4 * self.n_pairs:
            raise ValueError("seq_len too short: the context and the queries need 4 x n_pairs tokens")

    @property
    def vocab(self) -> int:
        return self.n_keys + self.n_values + 1


@dataclass(frozen=True)
class MQARVariantTask:
    """The three differences between MQARTask (with n_queries = n_pairs / 2) and ZoologyMQARTask as switches (Amendment 20), for a factorial ablation:
    all_queried (every pair queried, else half of them), echo_value (the value follows each query key in the input), power_law (query positions on
    Zoology's (key, value) slot grid with its power-law weights; else uniform). All False is MQARTask's generator and all True ZoologyMQARTask's, draw
    for draw (tests/test_mqar_variant.py). Mixed cells: if echo_value or power_law, positions are on the slot grid (power-law or uniform weights);
    only with both False are they uniform over every position after the context, as in MQARTask."""
    seq_len: int = 256
    n_pairs: int = 4
    n_keys: int = 16
    n_values: int = 16
    all_queried: bool = False
    echo_value: bool = False
    power_law: bool = False
    power_a: float = 0.01

    def __post_init__(self):
        if self.n_pairs > self.n_keys or self.n_pairs < 2:
            raise ValueError("need 2 <= n_pairs <= n_keys")
        if self.seq_len < 4 * self.n_pairs:
            raise ValueError("seq_len too short: the context and the queries need 4 x n_pairs tokens")

    @property
    def vocab(self) -> int:
        return self.n_keys + self.n_values + 1


def mqar_variant_batch(task: MQARVariantTask, batch: int, seed: int, split: str, index: int) -> tuple[Tensor, Tensor]:
    rng = rng_for(seed, split, index)
    L, P = task.seq_len, task.n_pairs
    Q = P if task.all_queried else P // 2
    grid = task.echo_value or task.power_law
    slots = (L - 2 * P) // 2
    w = (np.arange(1, slots + 1) / slots) ** (task.power_a - 1) if task.power_law else np.ones(slots)
    w /= w.sum()
    filler = task.vocab - 1
    x = np.full((batch, L), filler, dtype=np.int64)
    y = np.full((batch, L), IGNORE, dtype=np.int64)
    for i in range(batch):
        keys = rng.choice(task.n_keys, size=P, replace=False)
        vals = task.n_keys + rng.integers(0, task.n_values, size=P)
        x[i, 0:2 * P:2], x[i, 1:2 * P:2] = keys, vals
        if grid:                                                        # draws in zoology_mqar_batch's order: positions, then which pairs
            pos = 2 * P + 2 * np.sort(rng.choice(slots, size=Q, replace=False, p=w))
            q = rng.permutation(P) if task.all_queried else rng.choice(P, size=Q, replace=False)
        else:                                                           # draws in mqar_batch's order: which pairs, then positions
            q = rng.choice(P, size=Q, replace=False)
            pos = np.sort(rng.choice(np.arange(2 * P, L), size=Q, replace=False))
        x[i, pos] = keys[q]
        if task.echo_value:
            x[i, pos + 1] = vals[q]
        y[i, pos] = vals[q]
    return torch.from_numpy(x), torch.from_numpy(y)


def selective_copy_batch(task: SelectiveCopyTask, batch: int, seed: int, split: str, index: int) -> tuple[Tensor, Tensor]:
    rng = rng_for(seed, split, index)
    L, M = task.seq_len, task.n_memorize
    body = L - M
    x = np.zeros((batch, L), dtype=np.int64)
    y = np.full((batch, L), IGNORE, dtype=np.int64)
    for i in range(batch):
        pos = np.sort(rng.choice(body, size=M, replace=False))
        data = rng.integers(2, task.vocab, size=M)
        x[i, pos] = data
        x[i, body:] = 1
        y[i, body:] = data                       # at output slot j the model must say the j-th data token
    return torch.from_numpy(x), torch.from_numpy(y)


def induction_batch(task: InductionTask, batch: int, seed: int, split: str, index: int) -> tuple[Tensor, Tensor]:
    rng = rng_for(seed, split, index)
    L, special = task.seq_len, task.vocab - 1
    x = rng.integers(0, special, size=(batch, L)).astype(np.int64)         # ordinary tokens only
    y = np.full((batch, L), IGNORE, dtype=np.int64)
    for i in range(batch):
        p = rng.integers(0, L - 2)                # special at p, its successor at p+1, special again at the end
        x[i, p] = special
        x[i, L - 1] = special
        y[i, L - 1] = x[i, p + 1]
    return torch.from_numpy(x), torch.from_numpy(y)


def mqar_batch(task: MQARTask, batch: int, seed: int, split: str, index: int) -> tuple[Tensor, Tensor]:
    rng = rng_for(seed, split, index)
    L, P, Q = task.seq_len, task.n_pairs, task.n_queries
    filler = task.vocab - 1
    x = np.full((batch, L), filler, dtype=np.int64)
    y = np.full((batch, L), IGNORE, dtype=np.int64)
    for i in range(batch):
        keys = rng.choice(task.n_keys, size=P, replace=False)
        vals = task.n_keys + rng.integers(0, task.n_values, size=P)
        x[i, 0:2 * P:2], x[i, 1:2 * P:2] = keys, vals
        q = rng.choice(P, size=Q, replace=False)                           # which pairs are queried
        slots = np.sort(rng.choice(np.arange(2 * P, L), size=Q, replace=False))   # positions of the query keys
        x[i, slots] = keys[q]
        y[i, slots] = vals[q]                    # at a query key the model must emit its value
    return torch.from_numpy(x), torch.from_numpy(y)


def zoology_mqar_batch(task: ZoologyMQARTask, batch: int, seed: int, split: str, index: int) -> tuple[Tensor, Tensor]:
    rng = rng_for(seed, split, index)
    L, P = task.seq_len, task.n_pairs
    slots = (L - 2 * P) // 2                                            # (key, value) slots after the context
    w = (np.arange(1, slots + 1) / slots) ** (task.power_a - 1)         # power-law density a x^(a-1): near the context is more likely
    w /= w.sum()
    filler = task.vocab - 1
    x = np.full((batch, L), filler, dtype=np.int64)
    y = np.full((batch, L), IGNORE, dtype=np.int64)
    for i in range(batch):
        keys = rng.choice(task.n_keys, size=P, replace=False)
        vals = task.n_keys + rng.integers(0, task.n_values, size=P)
        x[i, 0:2 * P:2], x[i, 1:2 * P:2] = keys, vals
        pos = 2 * P + 2 * np.sort(rng.choice(slots, size=P, replace=False, p=w))   # every pair queried once, in random order
        order = rng.permutation(P)
        x[i, pos], x[i, pos + 1] = keys[order], vals[order]
        y[i, pos] = vals[order]                  # at a query key the model must emit its value (which then follows in the input)
    return torch.from_numpy(x), torch.from_numpy(y)


# ----------------------------------------------------------------------------------------------------- text

@dataclass(frozen=True)
class TextTask:
    seq_len: int = 256
    val_fraction: float = 0.1


def text_to_ids(text: str) -> np.ndarray:
    """Byte-level ids (vocab 256): lossless for any text, no tokenizer to train."""
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)


def text_batch(ids: np.ndarray, task: TextTask, batch: int, seed: int, split: str, index: int) -> tuple[Tensor, Tensor]:
    """Random windows. train windows come from the first (1-val_fraction) of the stream, eval from the last part,
    so no eval byte is ever in a train window."""
    n_train = int(len(ids) * (1 - task.val_fraction))
    lo, hi = (0, n_train) if split == "train" else (n_train, len(ids))
    if hi - lo < task.seq_len + 1:
        raise ValueError(f"{split} part of the text has {hi - lo} tokens; need more than seq_len={task.seq_len}")
    rng = rng_for(seed, split, index)
    starts = rng.integers(lo, hi - task.seq_len, size=batch)
    win = np.stack([ids[s:s + task.seq_len + 1] for s in starts])
    return torch.from_numpy(win[:, :-1].copy()), torch.from_numpy(win[:, 1:].copy())


def train_bpe(texts, vocab_size: int):
    """Small BPE (Hugging Face `tokenizers`, optional package) trained on an iterator of strings.
    Round trip tested on the laptop and on Kaggle (tests/test_data.py)."""
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as e:
        raise ImportError("train_bpe needs the optional package `tokenizers`") from e
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()      # without it decode() leaves the byte-level markers in the text
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<unk>", "<eos>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return tok


def encode_stream(tok, texts, batch: int = 1000) -> np.ndarray:
    """All stories as one token stream, each story followed by <eos>, so a window may cross a story boundary."""
    eos = tok.token_to_id("<eos>")
    out, buf = [], []
    for t in texts:
        buf.append(t)
        if len(buf) == batch:
            out += [np.array(e.ids + [eos], dtype=np.int64) for e in tok.encode_batch(buf)]
            buf = []
    if buf:
        out += [np.array(e.ids + [eos], dtype=np.int64) for e in tok.encode_batch(buf)]
    return np.concatenate(out)


def lm_batch(train_ids: np.ndarray, val_ids: np.ndarray, seq_len: int, batch: int, seed: int, split: str, index: int) -> tuple[Tensor, Tensor]:
    """Random windows from separate train and validation streams (E5: the validation stories never enter the tokenizer or a train window)."""
    ids = train_ids if split == "train" else val_ids
    if len(ids) < seq_len + 1:
        raise ValueError(f"{split} stream has {len(ids)} tokens; need more than seq_len={seq_len}")
    starts = rng_for(seed, split, index).integers(0, len(ids) - seq_len, size=batch)
    win = np.stack([ids[s:s + seq_len + 1] for s in starts]).astype(np.int64)      # ids may be a uint16 memmap
    return torch.from_numpy(win[:, :-1].copy()), torch.from_numpy(win[:, 1:].copy())


def tinystories_texts(split: str = "train", limit: int | None = None):
    """Yield TinyStories stories (needs the optional `datasets` package and network access; not used by tests)."""
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split="train" if split == "train" else "validation", streaming=True)
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            return
        yield row["text"]


# ------------------------------------------------------------------------------------- hand-written solvers

def solve_selective_copy(x: Tensor, task: SelectiveCopyTask) -> Tensor:
    """What a perfect model outputs at the target positions: the data tokens (id >= 2) in order of appearance."""
    out = torch.full_like(x, IGNORE)
    for i in range(x.shape[0]):
        data = x[i, : task.seq_len - task.n_memorize]
        out[i, task.seq_len - task.n_memorize:] = data[data >= 2]
    return out


def solve_induction(x: Tensor, task: InductionTask) -> Tensor:
    special = task.vocab - 1
    out = torch.full_like(x, IGNORE)
    for i in range(x.shape[0]):
        p = int((x[i, :-1] == special).nonzero()[0])     # first occurrence; the last token is the query
        out[i, -1] = x[i, p + 1]
    return out


def solve_mqar(x: Tensor, task: MQARTask) -> Tensor:
    out = torch.full_like(x, IGNORE)
    P = task.n_pairs
    for i in range(x.shape[0]):
        table = {int(x[i, 2 * j]): int(x[i, 2 * j + 1]) for j in range(P)}
        for t in range(2 * P, x.shape[1]):
            if int(x[i, t]) in table:
                out[i, t] = table[int(x[i, t])]
    return out

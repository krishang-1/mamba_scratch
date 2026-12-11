"""E5 data: about 100M BPE tokens of TinyStories train plus the whole validation split, as uint16 streams, with the tokenizer and a README.

    .venv\\Scripts\\python.exe scripts\\prepare_tinystories.py --out data\\tinystories_bpe4096

Source: Hugging Face dataset roneneldan/TinyStories (parquet shards, `train` and `validation` splits), read with `datasets`; needs network.
The tokenizer (byte-level BPE, 4096, special tokens <unk>=0 and <eos>=1) is trained on train stories only; every story is followed by <eos>.
The train stream is cut at the first story boundary at or after --tokens tokens.
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from mamba.data import encode_stream, tinystories_texts, train_bpe


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/tinystories_bpe4096")
    ap.add_argument("--tokens", type=int, default=100_000_000)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--stories", type=int, default=470_000, help="train stories to read; must hold at least --tokens tokens")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train_texts = list(tinystories_texts("train", a.stories))
    print(f"read {len(train_texts)} train stories in {time.time() - t0:.0f}s", flush=True)
    tok = train_bpe(train_texts, a.vocab)
    tok.save(str(out / "tokenizer.json"))
    ids = encode_stream(tok, train_texts)
    eos = tok.token_to_id("<eos>")
    ends = np.flatnonzero(ids == eos)
    if len(ids) < a.tokens:
        sys.exit(f"only {len(ids)} tokens in {len(train_texts)} stories; raise --stories")
    n_stories = int(np.searchsorted(ends + 1, a.tokens)) + 1              # first story boundary at or after a.tokens
    train_ids = ids[: ends[n_stories - 1] + 1]
    val_texts = list(tinystories_texts("validation"))
    val_ids = encode_stream(tok, val_texts)
    assert int(max(train_ids.max(), val_ids.max())) < a.vocab
    for name, arr in (("train", train_ids), ("val", val_ids)):
        arr.astype(np.uint16).tofile(out / f"{name}.u16.bin")
    sample = [train_texts[i] for i in (0, 1000, n_stories - 1)] + val_texts[:2]
    roundtrip = all(tok.decode(e.ids) == t for t, e in zip(sample, tok.encode_batch(sample)))
    info = {"source": "huggingface.co/datasets/roneneldan/TinyStories (parquet shards)", "licence": "cdla-sharing-1.0 (from the dataset card)",
            "vocab": tok.get_vocab_size(), "special_tokens": {"<unk>": tok.token_to_id("<unk>"), "<eos>": eos},
            "train_stories": n_stories, "train_tokens": int(len(train_ids)), "train_bytes_utf8": sum(len(t.encode()) for t in train_texts[:n_stories]),
            "val_stories": len(val_texts), "val_tokens": int(len(val_ids)), "val_bytes_utf8": sum(len(t.encode()) for t in val_texts),
            "tokenizer_trained_on_train_stories": len(train_texts), "dtype": "uint16 little-endian, one token stream, <eos> after every story",
            "decode_roundtrip_on_5_stories": bool(roundtrip), "prepared_s": round(time.time() - t0)}
    info["bytes_per_token_train"] = round(info["train_bytes_utf8"] / info["train_tokens"], 3)
    info["sha256"] = {f: sha256(out / f) for f in ("train.u16.bin", "val.u16.bin", "tokenizer.json")}
    (out / "counts.json").write_text(json.dumps(info, indent=1))
    (out / "README.md").write_text(f"""# TinyStories, BPE 4096, as uint16 token streams

Source: {info['source']}. Licence: {info['licence']}; the data are the original authors' (Eldan & Li, "TinyStories", arXiv 2305.07759); this is a re-tokenised copy for reproducing experiment E5 of the mamba_scratch repository.

Files
- `train.u16.bin`: {info['train_tokens']:,} tokens ({info['train_stories']:,} train stories, first stories of the `train` split in dataset order), uint16 little endian, `<eos>` (id {eos}) after every story.
- `val.u16.bin`: {info['val_tokens']:,} tokens, the whole `validation` split ({info['val_stories']:,} stories), same format.
- `tokenizer.json`: byte-level BPE, vocabulary {info['vocab']}, special tokens {info['special_tokens']}, trained (Hugging Face `tokenizers`) on {info['tokenizer_trained_on_train_stories']:,} train stories only; no validation story was seen by it.
- `counts.json`: all counts, `sha256` of each file below.

SHA-256: {json.dumps(info['sha256'], indent=1)}

Made by `scripts/prepare_tinystories.py` in the repository, in {info['prepared_s']} s. Bytes per token on train: {info['bytes_per_token_train']}. Decode round trip checked on 5 stories: {info['decode_roundtrip_on_5_stories']}.
Load: `np.fromfile(path, dtype=np.uint16)` or `np.memmap`.
""")
    print(json.dumps(info, indent=1), flush=True)


if __name__ == "__main__":
    main()

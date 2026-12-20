# ADR-0011: Dataset engine (M2)
Status: accepted (owner approved the M2 architecture, 18 December 2026).

**Pipeline.** `dataset-config.v1` → `data.prepare` → a dataset directory (`manifest.json`, `train.bin`, `validation.bin`) → `data.open_dataset` → token windows for a sequence length chosen at read time. Python owns all of it (ADR-0009). The two contracts are additive. No M0 or M1 schema changes.

**Install.** The byte tokenizer and `prepare` need only the standard library. Two extras:
- `data` (NumPy): memory-mapped reading.
- `hf-tokenizers` (Hugging Face Tokenizers): `tokenizer.json` files.

## Sources
Every source is UTF-8; a leading BOM is ignored. Invalid UTF-8 is an error that names the source; there is no replacement mode. Every mode is explicit in the config.

| Format | Required options | One document is |
|---|---|---|
| `text` | `document`: `file`, `line` or `paragraph` | The whole file; one line without its terminator; or a run of lines between blank (whitespace-only) lines |
| `jsonl` | `field` | The string value of `field` in each line's JSON object. Whitespace-only lines are not records |
| `csv` | `column`, `delimiter` (one character) | The value of `column` in each row. The header row is required |

- **Malformed record:** a JSONL line that is not strict JSON (NaN, Infinity and duplicate keys are rejected), not an object, or whose field is missing or not a string. Or a CSV row with too few or too many fields. `malformed_records: error` stops; `skip` counts the record and keeps the first 10 as `(source index, line, reason)`. A CSV column missing from the header is always an error: it is a config mistake, not a bad record.
- **Blank document:** empty or whitespace-only after normalization. `blank_documents: skip` counts it; `error` stops.
- **Memory:** `text`/`file` holds one whole file in memory. Every other mode streams. Source bytes are hashed while they are read.

## Order of operations
For each document: normalize, then the blank check, then the split, then tokenize, then append EOS.

**Normalize**, in this order, each step explicit:
1. Unicode form (`none`, `nfc` or `nfkc`).
2. Newlines (`keep`, or `lf`: turns `\r\n` and `\r` into `\n`).
3. `strip`: removes leading and trailing whitespace.

**Split** happens before tokenization. It depends only on the normalized text, the seed and the fraction:

```
u = int.from_bytes(sha256(b"neuronforge-split-v1\0" + str(seed) + b"\0" + utf8(text))[:8], "big") / 2**64
validation if u < validation_fraction, else train
```

- **Deterministic:** independent of document order and streamable. Python `hash()` is never used.
- **No leakage:** identical normalized documents always land in the same split, so exact duplicates cannot leak across it.
- **Monotonic:** raising the fraction only moves documents from train to validation.
- **Approximate:** the fraction is not exact, and the actual counts are recorded.
- **Empty splits:** with `validation_fraction > 0`, an empty train or validation split is an error. With 0, validation is empty by design.

## Tokenizers
`encode_batch(texts) → list[list[int]]`, `eos_id`, `vocab_size`, `identity()`.

- **`byte`:** IDs 0–255 are the UTF-8 bytes of the text, 256 is EOS, vocabulary 257. No dependencies. This is a byte tokenizer, not byte-level BPE.
- **`huggingface`:** a local `tokenizer.json`, read from disk and never downloaded. `eos_token` must be in its vocabulary. Encoding uses `add_special_tokens=False`, because NEURON appends EOS itself; a post-processor template would otherwise add a second one. Its identity is the file's SHA-256, the vocabulary size, the EOS token and ID, and the `tokenizers` version. Any ID at or above the vocabulary size is an error.
- **Supported versions:** `tokenizers>=0.21,<1`. Version 1.0 removed the `Tokenizer` methods used here, so an installed 1.x gives a `DataError` naming the supported range. The installed library version is recorded in the manifest (`tokenizer.library`) for provenance but excluded from the fingerprint, so identical token files produced under 0.22.2 and 0.23.3 get the same fingerprint. A version that tokenizes differently still changes it, through the split file hashes.

## Storage
- **Token files:** each split is one flat stream: document tokens, then EOS, repeated. Stored raw: `uint16` little-endian when `vocab_size ≤ 65536`, otherwise `uint32`. No header. Readable by `numpy.memmap` and by Rust.
- **Why not `.npy`:** its header needs the length before streaming starts.
- **The manifest records:** for each file its dtype, endianness, token count, size and SHA-256, plus documents and the longest document. Also per-source content hashes, processing options, tokenizer identity, format version, statistics and the fingerprint.

## Identity
The fingerprint is the SHA-256 of the RFC 8785 canonical manifest without `fingerprint` and without `tokenizer.library` (`neuronforge.data.store.dataset_fingerprint`). It is the rule of the other documents, minus one provenance field. The tokenizer file hash, vocabulary size, EOS token and id, processing options, output file hashes and format version all stay in it. The manifest holds **no paths and no producer version**; the tokenizers version it holds is not verified on open. Moving or renaming a source or tokenizer file changes nothing. Changing content, processing options, tokenizer identity or output does change it. Sequence length is not part of it.

## Publishing
`prepare` refuses an existing output path. It writes into a temporary sibling directory, re-hashes the written token files against what it recorded, validates the manifest against its schema, writes `manifest.json` last, fsyncs, then renames the directory into place. Any failure removes the temporary directory.
- **Limit:** the existence check and the rename are not one atomic step. A directory created in between would be refused by the rename on Windows, but on POSIX an *empty* directory there would be replaced.

## Reading
`open_dataset(path, verify=...)`:
- **`"metadata"`:** strict JSON, schema, fingerprint, file presence, size equal to tokens × item size. Cost does not grow with the data.
- **`"full"`:** also streams every file through SHA-256.

## Packing semantics (read time)
For a split of N tokens and sequence length T:
- **Window i** is `tokens[i·T : i·T + T + 1]`. Inputs are the first T tokens, and targets are the same positions shifted by one. There are `max(0, (N − 1) // T)` windows.
- **Token 0** is an input but never a target, because there is no BOS.
- **Tail:** `N − 1 − windows·T` trailing tokens cannot complete a window. They are never targets and are reported as `tail_tokens`. Nothing is deleted from storage.
- **Cross-document attention:** documents are only separated by EOS, so causal attention in one window can see tokens of the previous document. This is the intended initial GPT training policy. Per-document masking would need M3 support.

Shuffling, epochs and the dataloader cursor (`dataloader.json`) belong to M3.

## Throughput (ADR-0009 M2 measurement)
- **Setup:** `benchmarks/data_pipeline.py` on 32.1 MB of real local text: the interpreter's standard-library `.py` files, 117,689 paragraph documents. Normalization NFC, LF and strip; validation fraction 0.01. Median of 3 runs, Windows 11, Intel family 6 model 154, Python 3.14.4.
- **Tokenizers:** the Hugging Face tokenizer is the GPT-2-vocabulary BPE `tokenizer.json` (50,363 tokens) of a locally cached Whisper tiny.en model, using tokenizers 0.22.2.

| Tokenizer | prepare | Throughput | Tokens/s | `open_dataset` metadata / full |
|---|---|---|---|---|
| byte | 4.58 s | 7.0 MB/s | 6.68 M | 20.5 ms / 77.3 ms |
| huggingface (BPE, 50,363) | 10.66 s | 3.0 MB/s | 1.38 M | 22.6 ms / 37.8 ms |

**Profile** (cProfile, 8 MB):
- With Hugging Face, its Rust `encode_batch` is the largest single cost (39%). The rest is spread over reading, `array.extend` and batching.
- With the byte tokenizer, `array.extend` (Python ints into the binary array) is the largest cost (21%).
- No single piece of NEURON code dominates, so per ADR-0009 nothing moves to Rust. If byte-tokenizer throughput matters later, the first step is replacing the per-id `extend`: a NumPy `frombuffer` path would need the `data` extra.
- This is one machine and not a regression baseline.

**Not decided here.** A dataset catalog (SQLite at M5), tokenizer training, padding as a remainder policy (needs a loss mask), and a replacement mode for invalid UTF-8.

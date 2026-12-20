# M2 addition: Kaggle mounted-dataset discovery

Implementation specification. Status: **proposed, not implemented**. Written 18 December 2026.

## 0. Read this first

### Goal
Inside a running Kaggle Notebook, find TXT, JSONL and CSV files in datasets the user has already attached, and pass a chosen file to the existing M2 preparation pipeline. No downloads, no new storage, no second pipeline.

### Design in one paragraph
Discovery ends in an ordinary **local file source**. A mounted Kaggle file is a file on disk, so the adapter's only job is to find it, prove that it is safe to read, and construct the same source object a local user would construct. Everything after that is unchanged and cannot tell the difference.

### What this spec was written from
- **Seen:** the M0 repository (schemas, ADR-0001 to 0009, fixtures) and the M2 summary in the request.
- **Not seen:** the M1 code and the original M2 plan. Names marked **[M2]** stand for whatever the existing plan calls that thing. Step K0 resolves them before any code is written.

### Findings that change the original request
1. **Datasets are not always directly under `/kaggle/input/`.** Notebooks in late 2026 report `/kaggle/input/datasets/<owner>/<slug>/`, competition data under `/kaggle/input/competitions/<slug>/`, and the older flat `/kaggle/input/<slug>/`. One report found two layouts in the same notebook. Listing the first level would show a "dataset" called `datasets`. Discovery must understand all three. ([mixed layouts](https://github.com/nephorion/kaggle-au-cadastre/pull/7), [competitions](https://github.com/yasumorishima/kaggle-competitions))
2. **`/kaggle/input` does exist outside Kaggle.** Kaggle's `kagglehub` library uses the same default path for its Colab cache. ([source](https://github.com/Kaggle/kagglehub/blob/main/src/kagglehub/colab_cache_resolver.py))
3. **The mount path can contain the dataset owner's account name.** It must not leak into fingerprints or manifests.

These are public reports, not Kaggle documentation. Step K7 confirms them in a real notebook.

## 1. Updated M2 architecture

```text
 local path given by user          Kaggle notebook
          │                              │
          │                  data/kaggle.py     detect, interpret mount layout
          │                              │
          │                  data/discovery.py  safe walk, path checks
          │                              │
          │                         MountedFile
          │                              │  .source(...)
          └──────────────┬───────────────┘
                         ▼
              existing local file source [M2]        ◄── the only meeting point
                         ▼
        existing TXT / JSONL / CSV readers [M2]  ──►  document stream
                         ▼
     existing normalization, split, tokenizer, packing [M2]
                         ▼
   data/output.py (default location, safety checks)  ──►  existing dataset store [M2]
```

Rules:

- Dependencies point one way. `kaggle` imports `discovery`; neither imports tokenizer, packing or store code. The pipeline never imports `kaggle`.
- `import neuronforge` must not import `neuronforge.data.kaggle`, read Kaggle variables or touch `/kaggle`.
- Python only. The work is a directory walk followed by existing readers, so ADR-0009 gives no reason for Rust. `neurond` may list directories itself in M5.
- Standard library only. No new dependency.

## 2. Files

```text
python/neuronforge/data/
├── kaggle.py        NEW  detect(), datasets(), dataset(); mount layout only
├── discovery.py     NEW  provider-neutral: MountedDataset, MountedFile, FileListing, safe walk, path checks
├── preview.py       NEW  bounded preview and field listing, for any local file source
├── output.py        NEW  output location and safety checks, for every source
└── (readers, normalization, split, tokenizer, packing, store)   existing [M2]

tests/unit/data/        test_kaggle.py  test_discovery.py  test_preview.py  test_output.py
tests/integration/      test_kaggle_prepare.py
docs/adr/               ADR with the next free number (section 11)
docs/guides/kaggle.md   NEW  one page
```

`preview.py` and `output.py` are separate because local users need them too. If the M2 plan already has an output check or a preview function, extend that one and drop the new file.

## 3. Public Python API

```python
# neuronforge/data/kaggle.py
def detect() -> KaggleEnvironment | None: ...
def datasets(*, root: Path | None = None) -> list[MountedDataset]: ...
def dataset(ref: str, *, root: Path | None = None) -> MountedDataset: ...

@dataclass(frozen=True)
class KaggleEnvironment:
    run_type: str            # raw variable value, e.g. "Interactive" or "Batch"; informational only
    input_root: Path         # /kaggle/input, which may not exist when nothing is attached
    working_root: Path       # /kaggle/working

# neuronforge/data/discovery.py
@dataclass(frozen=True)
class MountedDataset:
    ref: str                 # "owner/slug", "competitions/slug" or "slug"
    kind: Literal["dataset", "competition", "unknown"]   # "unknown": flat layout does not say
    path: Path
    def files(self, *, max_entries: int = 100_000, max_depth: int = 32) -> FileListing: ...
    def file(self, relative_path: str) -> MountedFile: ...

@dataclass(frozen=True)
class MountedFile:
    dataset_ref: str
    relative_path: str       # POSIX form, relative to the dataset
    size: int                # bytes
    format: Literal["txt", "jsonl", "csv"]
    path: Path
    def fields(self) -> list[str]: ...          # JSONL keys or CSV columns; [] for TXT
    def preview(self, n: int = 5, *, text_field: str | None = None, max_bytes: int = 1_048_576) -> Preview: ...
    def source(self, *, text_field: str | None = None) -> LocalFileSource: ...   # [M2] type

@dataclass(frozen=True)
class FileListing:
    files: tuple[MountedFile, ...]
    unsupported: Mapping[str, int]              # suffix -> count, e.g. {".png": 70000}
    skipped: tuple[SkippedEntry, ...]           # (relative_path, reason), at most 1,000 kept
    skipped_count: int                          # true total
    truncated: bool                             # a limit was reached

@dataclass(frozen=True)
class Preview:
    records: tuple[str, ...]                    # each cut to 500 characters
    truncated: bool                             # the file continues past what was read
```

JSONL and CSV both use `text_field`. If M2 already has separate names for the JSONL field and CSV column, use those instead.

### Usage

```python
from neuronforge import data
from neuronforge.data import kaggle

for ds in kaggle.datasets():
    print(ds.ref, ds.kind)

ds = kaggle.dataset("someone/movie-reviews")     # or just "movie-reviews" if unambiguous
listing = ds.files()
for f in listing.files:
    print(f.relative_path, f.format, f.size)

f = ds.file("train/reviews.csv")
print(f.fields())                                # ['id', 'review', 'label']
print(f.preview(3, text_field="review").records)

prepared = data.prepare(f.source(text_field="review"), name="reviews")   # existing entry point [M2]
# written to /kaggle/working/neuron-datasets/reviews
```

Local use does not change:

```python
prepared = data.prepare(data.LocalFileSource("reviews.csv", text_field="review"), output_dir="out/reviews")
```

### Errors
Use the existing M1/M2 exception base and code style (`E_...`). Every message names the path or ref and the next action.

| Code | When |
|---|---|
| `E_KAGGLE_NOT_DETECTED` | `datasets()` or `dataset()` without `root`, outside Kaggle. Message: use a local path, or pass `root=` |
| `E_DATASET_NOT_FOUND` | Unknown ref. Lists available refs |
| `E_DATASET_AMBIGUOUS` | A bare slug matches several. Lists the full refs |
| `E_PATH_INVALID` | Absolute, empty, `..`, NUL, or leaves the dataset after resolving |
| `E_SOURCE_NOT_FOUND` | Missing, not a regular file, or a symlink |
| `E_FORMAT_UNSUPPORTED` | Suffix not in the reader registry |
| `E_FIELD_NOT_FOUND` | Field missing. Lists available fields |
| `E_RECORD_TOO_LARGE` | Preview: no complete JSONL or CSV record within `max_bytes` |
| `E_OUTPUT_IN_INPUT`, `E_OUTPUT_EXISTS`, `E_OUTPUT_NOT_WRITABLE` | Section 6 |

`datasets()` raises outside Kaggle instead of returning `[]`, because an empty list already means "in Kaggle, nothing attached".

## 4. Environment detection

`detect()` returns a `KaggleEnvironment` only if **both** hold:

1. `KAGGLE_KERNEL_RUN_TYPE` is set and not empty.
2. `/kaggle/working` is a directory.

| Situation | Variable | `/kaggle/working` | Result |
|---|---|---|---|
| Kaggle notebook, interactive or saved run | Set | Yes | Detected |
| Kaggle, nothing attached | Set | Yes | Detected, `datasets()` is `[]` |
| Colab with a `kagglehub` cache in `/kaggle/input` | Unset | Not expected | `None` |
| Local machine where someone created `/kaggle/input` | Unset | Maybe | `None` |
| Local machine with the variable exported by accident | Set | No | `None` |
| Kaggle's Docker image run locally | Usually unset | Maybe | `None`; use `root=` |

- `kagglehub` names this variable its notebook environment variable, which makes it the best available indicator.
- **Do not compare its value.** Some tools test for `"Interactive"` only and therefore miss saved ("Batch") runs.
- `/kaggle/input` is never evidence, in either direction.
- Evaluate on each call. No caching and no import-time work, so tests can change the environment.
- Do not use `KAGGLE_USERNAME` or `KAGGLE_KEY`: they are API credentials that exist on ordinary laptops. Never read, log or store any other `KAGGLE_*` value. Several are tokens.
- An explicit `root=` skips detection. It also serves tests and the Docker case.

This is a convenience check, not a security control. A user can fake it and only affects themselves.

## 5. Discovery and selection

### 5.1 Finding datasets
Resolve the root once; the root itself may be a symlink. Then look at its direct children:

| Path | Interpretation |
|---|---|
| `<root>/datasets/<owner>/<slug>/` | `kind="dataset"`, ref `owner/slug` |
| `<root>/competitions/<slug>/` | `kind="competition"`, ref `competitions/slug` |
| `<root>/<slug>/` | `kind="unknown"`, ref `slug` |

- `datasets` and `competitions` count as group folders only if they contain no regular files directly. Otherwise each is a flat dataset with that slug.
- For `datasets`, this also applies one level down: an `<owner>` folder that directly contains regular files means the whole `datasets` folder is treated as flat.
- Other top-level folders, including possible `models` or notebook outputs, are listed as flat entries. No special handling.
- Files directly in the root are ignored.
- A dataset folder that is a symlink is accepted only if it resolves inside the root. If two entries resolve to the same folder, keep the more specific ref (`owner/slug` over `slug`).
- This step lists at most three levels and opens no files.
- Sort by ref. An unreadable child is skipped; an unreadable root raises.

`dataset(ref)` matches a full ref first, then a bare slug if exactly one dataset has it.

### 5.2 Listing files
`files()` walks one dataset, only when called.

- Use `os.scandir` iteratively, with entry metadata from `stat(follow_symlinks=False)`. **Never open a file.** A 50 GB CSV costs the same as a 1 KB one.
- Format comes from the suffix, case-insensitively, through the **existing reader registry [M2]**. Do not write a second suffix list. `.csv.gz` is unsupported.
- Unsupported files are counted by suffix, not listed. Image datasets can hold hundreds of thousands.
- Every entry counts towards `max_entries`, supported or not. At a limit, stop and set `truncated=True`.
- Sort by relative POSIX path. With `truncated=True`, the order is stable but which files were reached may not be; document this.

| Entry | Action | Reason string |
|---|---|---|
| Symlink, to a file or folder | Skip, never follow | `symlink` |
| Socket, device, FIFO | Skip | `not_regular_file` |
| Permission or I/O error | Skip, continue | `unreadable` |
| Name that is not valid UTF-8 | Skip | `undecodable_name` |
| `__MACOSX/` and `._*` | Skip | `archive_metadata` (left by macOS zips; `._data.csv` is not a CSV) |
| Zero-byte file | List it, `size=0` | Preparation reports the empty input |

### 5.3 Selecting a file
`file(relative_path)` works without calling `files()` first, so it repeats the checks:

1. Reject empty, NUL, absolute paths, Windows drives and any `..` component.
2. Walk the components from the dataset folder with `lstat`. Reject any symlink.
3. Resolve and require the result to be inside the resolved dataset folder. Use `Path.is_relative_to`, never a string prefix: `/kaggle/input/data-evil` starts with `/kaggle/input/data`.
4. Require a regular file with a supported suffix.

`source()`, `fields()` and `preview()` repeat steps 2 to 4 immediately before opening. A small race remains. It is acceptable because the mount is read-only and the user runs the notebook.

### 5.4 Fields and preview
- `fields()` for CSV returns the header, for JSONL the union of keys in the first 20 objects whose value is a string in at least one. Within the same `max_bytes` limit.
- Both must go through the existing readers' decoding, CSV dialect and JSON rules. If the CSV header logic is buried inside a reader, extract it into a shared function. Do not write another parser.
- `preview(n)` accepts 1 to 100 and reads at most `max_bytes`, whatever the record size. `itertools.islice` over a reader is **not enough**: one TXT document may be the entire file.
- Implement the limit by giving the reader a byte stream that ends early:

| Format | When the limit cuts the file |
|---|---|
| JSONL | End at the last newline inside the limit |
| CSV | End at the limit and drop the last record, since a quoted field can span lines |
| TXT | Show the prefix. Drop an incomplete final UTF-8 character |

- Preview shows text before normalization, and says so in its docstring.
- `text_field` is required for JSONL and CSV. Without it, raise `E_FIELD_NOT_FOUND` with the available names. Never guess `text`.

## 6. Read-only and output safety

**Reading.** Open sources with mode `rb` only. Nothing in `kaggle.py`, `discovery.py` or `preview.py` may create, rename, delete, `chmod` or `touch`. Temporary files always go beside the output.

**Choosing the output folder.**

1. Explicit `output_dir`, if given.
2. Otherwise `/kaggle/working/neuron-datasets/<name>`, if `detect()` succeeds.
3. Otherwise the existing local default [M2].

`<name>` must match `^[A-Za-z0-9][A-Za-z0-9._-]{0,98}$` without `..`, which is M0's `safe_basename` rule. Use the default location based on the environment, not on the source type.

**Checks, in this order, before any input is read:**

1. Resolve the output path, including symlinks in existing parents.
2. `E_OUTPUT_IN_INPUT` if it is the input root, inside it, or a parent of it. The input root is the Kaggle root when detected or the `root=` the source came from. This also applies when `/kaggle/input` happens to be writable.
3. `E_OUTPUT_EXISTS` if it exists, unless it is an empty directory. Creating a new version means a new name; there is no `overwrite=` option.
4. Create missing parents, then create and delete a uniquely named probe file. Failure is `E_OUTPUT_NOT_WRITABLE`. Do not use `os.access`: it is unreliable on Windows and on read-only mounts.
5. Warn if free space is below the estimated output. For the byte tokenizer that is about `input bytes × bytes per stored token`. Warn only; the estimate is rough.

**Writing.** Keep the existing store's atomic-write behaviour if M2 defines it. If it does not, build in a sibling `<name>.tmp-<random>`, write the manifest last, then rename. Create the final name exclusively, so two notebook cells cannot both win. On failure, remove only the temporary folder this call created.

## 7. Integration with existing M2

| Existing part | Change |
|---|---|
| Local file source | None. `MountedFile.source()` constructs it |
| Readers | None in parsing. They must accept an already open binary stream for bounded preview; if they only take paths, add that as an internal parameter |
| Normalization, split, EOS, tokenizer, packing | None |
| `prepare` | Calls `output.py` before reading. Must not mention Kaggle except through the default folder |
| Store, manifest, fingerprint, verification | None |

**The fingerprint must not depend on location.** The same bytes with the same options must give the same dataset fingerprint from `/kaggle/input/datasets/a/b/x.csv`, `/kaggle/input/b/x.csv` and `C:\data\x.csv`. Otherwise a run trained on Kaggle cannot be matched to the dataset locally.

If the planned manifest stores an absolute source path, stop and raise it in K0. Recommended: store the file name, size and SHA-256 only, and nothing about its location.

**One source is one file,** as requested. Combining several files is not part of this feature.

## 8. Test plan

All tests use `tmp_path`, `monkeypatch` and injected roots. No test may touch the real `/kaggle`, use the network or need Kaggle. The two fixed default paths are module constants that tests replace.

### Detection
| # | Case | Expected |
|---|---|---|
| 1 | Variable set to `Interactive`, `Batch` and an unknown value, working folder exists | Detected each time |
| 2 | Variable unset, input folder exists (the Colab case) | `None` |
| 3 | Variable set, no working folder; variable empty | `None` |
| 4 | Detected, input folder missing | `datasets() == []` |
| 5 | Not detected, no `root` | `E_KAGGLE_NOT_DETECTED` |
| 6 | Not detected, `root=` given | Works |
| 7 | `import neuronforge` in a fresh process | `neuronforge.data.kaggle` not in `sys.modules` |
| 8 | Fake token in a `KAGGLE_*` variable | Absent from every repr, error and manifest |

### Discovery
| # | Case | Expected |
|---|---|---|
| 9 | Nested, competition and flat layouts together | Three datasets with the right refs and kinds |
| 10 | Flat dataset whose slug is `datasets`, holding files | One flat dataset |
| 11 | Same slug from two owners | Bare slug is ambiguous, full refs work |
| 12 | Flat symlink to a nested dataset; symlink leaving the root | Listed once; not listed |
| 13 | Files at several depths, upper-case suffixes | Found, sorted, sizes right |
| 14 | Unsupported files, `.csv.gz`, `__MACOSX`, `._x.csv` | Counted or skipped as specified |
| 15 | Empty dataset, zero-byte file | Empty listing; file listed |
| 16 | Unreadable folder, injected `PermissionError` | Skipped, the rest is listed |
| 17 | `max_entries` and `max_depth` reached | `truncated=True` |
| 18 | Listing while `open` is patched to fail | Succeeds, so no file was opened |

### Paths
| # | Case | Expected |
|---|---|---|
| 19 | `../x`, `a/../../x`, `/etc/passwd`, `C:\x`, empty, NUL | `E_PATH_INVALID` |
| 20 | Sibling folder sharing a prefix (`data` and `data-evil`) | Rejected |
| 21 | Symlinked file; symlinked parent folder; file swapped for a symlink after selection | Rejected, the last one at open |
| 22 | FIFO (POSIX only) | Rejected without blocking |

### Preview and fields
| # | Case | Expected |
|---|---|---|
| 23 | 5 GB sparse TXT file | Returns at once; a counting stream shows at most `max_bytes` read |
| 24 | JSONL and CSV cut by the limit, including a quoted newline in CSV | Only complete records |
| 25 | JSONL with one line above the limit | `E_RECORD_TOO_LARGE` |
| 26 | Missing or absent `text_field` | `E_FIELD_NOT_FOUND` listing the fields |
| 27 | Preview records and the first records from the normal reader | Equal, before the 500-character cut |
| 28 | TXT cut inside a multi-byte character | No decoding error |

### Output
| # | Case | Expected |
|---|---|---|
| 29 | Detected, no `output_dir` | Under the fake working folder |
| 30 | Explicit `output_dir` | Used |
| 31 | Output equal to, inside, or parent of the input; through a symlink | `E_OUTPUT_IN_INPUT` |
| 32 | Existing prepared dataset | `E_OUTPUT_EXISTS`, every byte unchanged |
| 33 | Probe write fails | `E_OUTPUT_NOT_WRITABLE`, no input read |
| 34 | Preparation fails halfway | No final folder, no temporary folder |

### Integration and regression
| # | Case | Expected |
|---|---|---|
| 35 | TXT, JSONL and CSV from a fake mount through the full pipeline | Passes the existing verification |
| 36 | Same file, prepared locally and from each mount layout | Identical `train.bin`, `val.bin` and fingerprint |
| 37 | Names, sizes, modification times and hashes of the whole input tree, before and after 35 | Identical |
| 38 | Manifest from a nested mount | Contains neither the owner name nor the mount path |
| 39 | Preparation of a file larger than a memory limit, run in a subprocess | Peak memory bounded, if the readers stream (see K0) |
| 40 | Every existing M0, M1 and M2 test | Passes unmodified |

**Platforms.** Run on the existing Linux, Windows and macOS matrix. Creating symlinks on Windows may need extra rights, so skip those tests there with a reason; they must run on Linux. Permission tests inject errors instead of using `chmod`, which root ignores.

M1 was tested on Windows. Kaggle is Linux, so green Linux CI for M1 is a condition for this feature.

## 9. Implementation order

Finish the base M2 pipeline first. This feature needs its readers, source object, store and verification.

| Base M2 | Then this feature |
|---|---|
| 1. Readers and document stream | **K0** Inspect and report (below). No code |
| 2. Normalization and split | **K1** `discovery.py`: walk, path checks. Tests 12 to 22 |
| 3. Byte tokenizer, `tokenizer.json` | **K2** `kaggle.py`: detection and layouts. Tests 1 to 11 |
| 4. EOS and packing | **K3** `output.py`. Tests 29 to 34 |
| 5. Store, manifest, fingerprint | **K4** `preview.py`. Tests 23 to 28 |
| 6. Memory mapping, verification | **K5** Connect to `prepare`. Tests 35 to 40 |
| | **K6** ADR, guide, STATUS.md |
| | **K7** Manual check in a real notebook |

If base M2 has not started, build K3 as part of base step 5, since every source needs it.

**K0: inspect and report before coding.** Answer each from the repository. Stop for the owner if any answer is "no".

| Question | If no |
|---|---|
| Do TXT, JSONL and CSV share one document-stream interface and one local source type? | Define it in base M2, not here |
| Is there a single suffix-to-reader registry? | Add it in the readers module |
| Do readers stream? What is one TXT document: file, paragraph or line? | Document the memory limit. If a whole file is one document, say so in the guide |
| Can readers take an open binary stream? | Add it as an internal parameter |
| Is the fingerprint independent of path and time? | **Blocker.** Fix in the M2 design first |
| Does the store write atomically and refuse existing folders? | Implement as in section 6 |
| What are the real names of `prepare`, the source type, field options and exception base? | Use them in place of the names here |

**K7: real notebook check.** Attach one owner dataset and one competition, then record:

1. `KAGGLE_KERNEL_RUN_TYPE` in an interactive session **and** in a saved run. Print only this variable.
2. The first three levels of `/kaggle/input`, and whether any dataset folder is a symlink. **If Kaggle mounts datasets as symlinks leaving `/kaggle/input`, rule 5.1 would hide them and must be revised.**
3. Python and PyTorch versions, which also closes the open check in ADR-0008.
4. List, preview and prepare a small CSV. Confirm verification passes.

## 10. Contracts that must not change

- All M0 schemas, including `run-meta.v1`, `checkpoint-manifest.v1`, `checkpoint-state.v1` (`dataloader`), `common.v1`, `event.v1` and `modelspec.v1`.
- `dataset_fingerprint` keeps the form `sha256:` plus 64 lower-case hex digits.
- `0001_init.sql`, `openapi.yaml` and the bundled API file.
- M0 and M1 fixtures, golden fingerprints and `tests/reference/`.
- M1 public API and ModelSpec behaviour.
- M2's manifest and binary token format, byte tokenizer (vocabulary 257), EOS placement and split algorithm.
- `pyproject.toml` runtime dependencies and the Python 3.12 minimum.

Schemas are closed, so adding a "source: kaggle" member to the M2 manifest would be a new manifest version. This feature does not need one.

## 11. New documents

**Schemas:** none. **Events:** none. **API endpoints:** none.

**ADR, next free number: "Mounted sources are local files".** Content:

> Kaggle support finds files that are already mounted and returns the ordinary local file source. Detection needs `KAGGLE_KERNEL_RUN_TYPE` and `/kaggle/working`; the input folder is never evidence. Three mount layouts are recognised. Symlinks inside datasets are not followed. Sources are opened read-only and output may not overlap the input. Dataset identity comes from content and options, never location. Rejected: a Kaggle-specific pipeline, the Kaggle API, a manifest field for the provider, a general provider plugin system (one provider does not justify it).

**`docs/guides/kaggle.md`**, one page: attach a dataset, the usage example above, where output goes, choosing another folder, and how to keep the result by saving a notebook version.

**`docs/STATUS.md`:** list under "Implemented but not tested on all platforms" until K7 passes.

## 12. Acceptance criteria

1. K0 answers are recorded and no blocker is open.
2. Tests 1 to 40 exist. They pass on Linux, and on Windows and macOS apart from listed, explained skips.
3. All earlier tests pass with no edits to them, and section 10's files are unchanged in the diff.
4. Test 36 proves equal fingerprints across local and all mount layouts.
5. Test 37 proves that the input tree is untouched.
6. No new runtime dependency, and no network code in the diff.
7. The K7 results are recorded in the ADR, with the date.
8. The owner has reviewed the ADR.

Until item 7 is done, describe the feature as "implemented, not verified on Kaggle".

## 13. Assumptions and open decisions

**Assumptions to verify**

| Assumption | Checked in |
|---|---|
| The three mount layouts are complete for datasets and competitions | K7 |
| Dataset folders are real folders or symlinks within `/kaggle/input` | K7 |
| The variable is present in saved runs as well as interactive ones | K7 |
| `/kaggle/working` does not exist in Colab | Not verified. Harmless, because the variable is also required |
| M2 readers stream, and the fingerprint ignores paths | K0 |

**Decisions for the owner.** The spec uses the default unless told otherwise.

| Decision | Default | Alternative |
|---|---|---|
| Competition data | Included, since it is mounted the same way. Users remain bound by competition rules | Datasets only |
| Outside Kaggle | `datasets()` raises a clear error | Return `[]` |
| Symlinks inside a dataset | Never followed | Follow when the target stays inside |
| Overwriting | Not possible; choose a new name | `overwrite=True` later, in all of M2 |

## 14. Out of scope
Kaggle API or CLI, any download, Hugging Face Hub, GitHub or URL imports, Colab discovery, Parquet, compressed files, multi-file sources, Studio UI, CLI commands, training and data loaders, databases.

# ADR-0012: Mounted sources are local files
Status: proposed. Implemented and tested on fake mounts; **not verified on Kaggle** (see "Real notebook check"). Awaiting owner review.

**Decision.** Kaggle support finds files that are already mounted and returns an ordinary `dataset-config.v1` source. Everything after that is the ADR-0011 pipeline, which cannot tell a mounted file from a local one. No schema, manifest, binary format or runtime dependency changes, and no network code.

| Module | Role |
|---|---|
| `neuronforge.data.kaggle` | Detection and mount layouts: `detect()`, `datasets()`, `dataset(ref)` |
| `neuronforge.data.discovery` | Provider-neutral listing and path checks: `MountedDataset`, `MountedFile`, `FileListing` |
| `neuronforge.data.preview` | Bounded preview and field listing for any local source |

`import neuronforge` and `import neuronforge.data` load none of them. `prepare` imports `kaggle` when called, only to find the default output folder and the input folder to protect.

## Detection
Needs both a non-empty `KAGGLE_KERNEL_RUN_TYPE` and a `/kaggle/working` folder, checked on every call. The value is not compared, because saved runs report a different one from interactive sessions. `/kaggle/input` is never evidence: `kagglehub` uses the same path in Colab. No other `KAGGLE_*` variable is read. Outside Kaggle, `datasets()` raises `E_KAGGLE_NOT_DETECTED`; an empty list means "in Kaggle, nothing attached". `root=` skips detection.

## Layouts
| Path under the root | Kind | Ref |
|---|---|---|
| `datasets/<owner>/<slug>` | `dataset` | `owner/slug` |
| `competitions/<slug>` | `competition` | `competitions/slug` |
| `<slug>` | `unknown` | `slug` |

`datasets` and `competitions` are groups only if they hold no regular files directly (for `datasets`, nor one level down); otherwise each is a flat dataset. A dataset folder may be a symlink only if it resolves inside the root.

## Reading safely
- **Listing** uses `scandir` and `lstat` and opens no file. It skips symlinks, special files, unreadable folders, undecodable names and macOS archive metadata, with a reason for each. `max_entries` and `max_depth` bound it and set `truncated`.
- **Selecting** rejects absolute paths, drives, `..` and NUL, checks every component with `lstat`, then requires the resolved path to be inside the dataset. The checks repeat on each `source()`, `fields()` and `preview()`. A race between `source()` and the later read in `prepare` remains. It is accepted: the mount is read-only and the user runs the notebook.
- **Preview** reads at most `max_bytes` per pass and gives that prefix to the ordinary readers, so there is no second parser. JSONL and CSV show only complete records. Naming a field costs one more pass over the same prefix.
- **Fields are never guessed.** `source()` needs `text_field` (JSONL, CSV) or `document` (text). For JSONL it must appear as a string in the first 20 objects; a field that first appears later needs a hand-written config source.

## Output
`prepare(config, name="reviews")` writes to `/kaggle/working/neuron-datasets/reviews` in a notebook. `prepare(config, output)` works as before. Before any input is read, `prepare` checks for overlap with the input (`E_OUTPUT_IN_INPUT`), an existing output (`E_OUTPUT_EXISTS`) and a writable parent (`E_OUTPUT_NOT_WRITABLE`). Low disk space only warns.

## K0: what the repository already had
| Question | Answer | Result |
|---|---|---|
| One document stream and one source type? | Yes: `SourceReader` and the config source object | Used as is |
| One suffix registry? | No: `READERS` is keyed by format name | `SUFFIXES` added beside it |
| Do readers stream? | Yes, except text `document: file`, which holds the file in memory | Stated in the guide |
| Do readers take an open stream? | No | Internal `stream=` parameter on `SourceReader` |
| Fingerprint independent of path and time? | Yes | No blocker |
| Atomic store that refuses existing folders? | Yes | Kept |
| Real names? | `prepare(config, output, root)`, `DataError`, `field`, `column` and `delimiter`, format `text` | Used instead of the specification's names |

## Differences from the specification
- **Existing output:** an empty folder is refused too. Renaming onto an existing folder fails on Windows, and an existing M2 test requires the refusal.
- **Missing parent:** created only for the default Kaggle location. For an explicit output it stays an error, as an existing M2 test requires.
- **No `output.py`:** `prepare` already had the output checks, so they were extended there, as the specification allows.
- **Write probe:** creating the build folder is the probe; there is no separate probe file.
- **`root=` case:** a config source does not carry its mount root, so pass the same folder to `prepare` as `input_root=`. Detected notebooks need nothing.
- **Error codes:** `DataError` gained an optional `code`. Errors that existed before and are not in the specification's table have none.
- **CSV preview:** the file is cut at the last newline and a record still inside quotes is dropped. The last complete record is kept, not dropped.

## Rejected
A Kaggle-specific pipeline, the Kaggle API, a manifest field for the provider, and a general provider plugin system (one provider does not justify it).

## Real notebook check (K7)
**Not done.** The three layouts, the variable in saved runs, and whether datasets are mounted as symlinks come from public reports, not from a notebook. If Kaggle mounts datasets as symlinks leaving `/kaggle/input`, discovery hides them and this ADR must be revised. The steps are in `docs/guides/kaggle.md`; record the results and the date here.

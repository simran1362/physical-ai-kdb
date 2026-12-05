# Submission: team `simran`

Each submission is a git tag of this repository plus the lake export made at that tag (`kdb export`).
Repository: <https://github.com/simran1362/physical-ai-kdb> (tags `submission-1` and `submission-2`).

| | Tag | Lake export | What it holds |
|---|---|---|---|
| Submission 1 | `submission-1` | `simran-349` | the kDB built from the 30 papers of the library. No row cites 2510.13626 |
| Submission 2 | `submission-2` | `simran-357` | the same kDB after one `kdb ingest kdb/papers/2510.13626.pdf`, and `reports/findings.md` (with `findings.pdf` and the row appendix `findings-rows.md`) |

## Restore and check

In a submission zip, `repo/` is this repository at the tag and `lake-export/simran-<snapshot>/` is the export.
From the folder the zip was unpacked into:

```bash
cd repo && uv sync && cd ..
uv run --project repo okf-restore lake-export/simran-<snapshot> restored   # checks every sha256 in manifest.json
uv run --project repo okf-validate repo/kdb --lake-config restored/kdb.toml
uv run --project repo okf-ground  repo/kdb --lake-config restored/kdb.toml
```

`okf-restore` writes `restored/kdb.toml`, which points at the restored catalog. `SUBMISSION.txt` at the top of
each zip gives these commands with the export's real name.

## Ask with the restored lake

Restore the export inside `repo/` and point the `[lake]` table of `repo/kdb.toml` at it (paths are relative
to `kdb.toml`); set `base_url` and `model` to any OpenAI-compatible server:

```bash
cd repo
uv run okf-restore ../lake-export/simran-<snapshot> lake-restored
#   kdb.toml [lake]:  catalog = "lake-restored/catalog/catalog.ducklake"
#                     data_path = "lake-restored/data/"
ollama pull gemma4:12b-it-qat
uv run kdb ask "Which models were trained on Open X-Embodiment, and in what role?"
uv run kdb ask "How does OpenVLA-OFT do on LIBERO-Long?" --show --save
uv run kdb history
```

See `README.md` for the design, and `reports/findings.md` (Submission 2) for what the last ingest changed.

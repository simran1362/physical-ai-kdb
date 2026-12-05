# Submission: team `simran`

Two submissions are in this repository. Each one is a git tag plus the lake export made at that tag.

| | Tag | Lake export | What it holds |
|---|---|---|---|
| Submission 1 | `submission-1` | `simran-S1SNAP` | the kDB built from the 30 papers of the library. No row cites 2510.13626 |
| Submission 2 | `submission-2` | `simran-S2SNAP` | the same kDB after one `kdb ingest kdb/papers/2510.13626.pdf`, and `reports/findings.md` |

## Restore and check

```bash
uv sync
uv run okf-restore lake-export/simran-S2SNAP restored     # checks every sha256 in manifest.json
uv run okf-validate kdb --lake-config restored/kdb.toml
uv run okf-ground  kdb --lake-config restored/kdb.toml
```

(`okf-restore` writes `restored/kdb.toml`, which points at the restored catalog.)

## Ask with the restored lake

```bash
ollama pull gemma4:12b-it-qat        # or set base_url / model in kdb.toml to any OpenAI-compatible server
uv run kdb ask "Which models were trained on Open X-Embodiment, and in what role?"
uv run kdb ask "How does OpenVLA-OFT do on LIBERO-Long?" --show --save
uv run kdb history
```

See `README.md` for the design, and `reports/findings.md` for what the Submission 2 ingest changed.

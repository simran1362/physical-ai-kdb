# Physical AI kDB: team `simran`

A Pydantic AI agent that compiles the 30 VLA papers of the course library into a grounded Knowledge DB.
Every row it writes cites a sentence or a table cell, by page and bbox, and that evidence is highlighted
in an annotated copy of the PDF.

**Lake exports (Google Drive):** https://drive.google.com/drive/folders/1kT_VX9s2uCUYPhr5HX0icmBk8sMLOwij
(`simran-349` is Submission 1, `simran-357` is Submission 2; restore one with `uv run okf-restore <folder> restored`)

**Demo video:** https://youtu.be/a-yV6XlL1Ls
(one uncut recording: a multi-paper question, a question the library cannot answer, `--show`, `--save` with okf-validate and okf-ground, and `history`. The `--show` images are in https://drive.google.com/drive/u/1/folders/1rHN-Co44uAQ4tXRt3S0Gh5VJAizC4AXw)

```
kdb/papers/<id>.pdf ─ ingest ─▶ facts (3-page chunks) + tables (one at a time) ─▶ rows ─ UpsertObjects ─▶ lake
                                        │ every quote checked with find_quote            │
                                        └──── highlights ─▶ kdb/annotated/<id>.pdf ──────┘ RegisterMedia
lake ─ ask ─▶ search tools ─▶ claims (row + evidence index) ─▶ paper / page / quote,  --show PNG,  --save analyses row
                                                         └──▶ history.sqlite (question, answer, citations, model,
                                                                tokens, git commit, lake snapshot, conversation)
```

## Quick start

```bash
uv sync
ollama pull gemma4:12b-it-qat               # or point kdb.toml at any OpenAI-compatible server
uv run kdb ingest kdb/papers/2406.09246.pdf  # one paper; changes only the rows it affects
uv run kdb ask "Which VLA models were trained on Open X-Embodiment, and in what role?"
uv run kdb ask "How does OpenVLA-OFT do on LIBERO-Long?" --show --save
uv run kdb history                           # or: history --paper 2406.09246, history --id 3 --conversation
uv run kdb standing                          # refresh the standing queries (ingest also does this)
uv run kdb export "<synced Drive folder>"    # a local folder that Google Drive syncs
uv run pytest                                # offline: no model server needed
```

The model server settings live in `kdb.toml`: `base_url`, `model`, `context` and, for OpenRouter,
`api_key_env`, the name of the environment variable that holds the key. No key is ever written in a file.
The reference run used Ollama 0.40 with `gemma4:12b-it-qat`, `OLLAMA_CONTEXT_LENGTH=16384`,
`OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`, on an RTX 4060 with 8 GB.

## What is where

| Path | What it holds |
|---|---|
| `kdbagent/pdfread.py` | PDF reading: two-column text read column by column; tables as cells with boxes. Side-by-side tables are split at the gutter, multi-block tables are read as one table in parts, and multi-level headers are kept |
| `kdbagent/ingest.py` | the ingest agents (facts, tables), their validators, and the merge into rows, contested rows and writes |
| `kdbagent/evidence.py` | MediaRefs: quotes and table values located the way okf-ground looks for them, plus highlights |
| `kdbagent/entities.py` | one row per paper, model and dataset, with names unique across all three (project.entity) |
| `kdbagent/terms.py` | ontology terms: label → IRI, narrower terms, menus for prompts |
| `kdbagent/ask.py` | the ask agent: search tools, claim validator, citations, `--save` |
| `kdbagent/show.py` | `--show`: the cited region with its highlight, as PNG (inline in iTerm2, WezTerm and kitty) |
| `kdbagent/history.py` | the question history, `history.sqlite` next to the kDB |
| `kdbagent/standing.py`, `standing.yaml` | standing queries, refreshed on every ingest (stretch) |
| `ontology/simran-robotics.yaml` | the team ontology extension (stretch): SIMPLER Visual Matching / Variant Aggregation, CALVIN D→D / ABC→D / ABCD→D, object picking, move near |
| `docs/long-papers.md` | how a paper longer than the context is read (stretch) |
| `scripts/build_library.py` | builds the kDB from the library, oldest paper first, with one commit per paper |
| `library.yaml` | the 31 papers with their pinned arXiv versions and titles; `ingest_last: 2510.13626` |
| `reports/findings.md`, `reports/findings.pdf` | the Submission 2 findings report (2 A4 pages) |
| `reports/findings-rows.md` | its appendix: every row the LIBERO-Plus ingest inserted or changed, with evidence and action |

## Ingest

`kdb ingest <pdf>` registers the PDF (RegisterMedia), then:

1. **Facts.** The body (pages 1-9, up to the references) goes to the model 3 pages at a time, with
   the names already in the lake and the COLLECTION and ROLE term labels. It returns models, datasets
   and training links, each with a quote. The output validator checks each quote:
   * it is on its page, located with `find_quote`; small slips are snapped to the exact sentence
   * a model quote names the model, and a dataset quote names the dataset and describes robot data
   * a collection method is backed by a sentence about how the data was collected
   * a training quote names the dataset and says the model was trained on it, and the role
     (pretraining, fine-tuning, co-training) matches what the quote says

   What is still wrong after the last retry is dropped.
2. **Tables.** Results tables (LIBERO, SIMPLER, CALVIN, LIBERO-Plus) are found anywhere in the paper
   and sent one at a time as cells. The model only says what each column is (suite, task, robot,
   perturbation, metric) and which model each row reports; "Ours" resolves to the paper's own model.
   Numbers never pass through the model: each value comes from its cell, with the cell's box.
   LIBERO and CALVIN tasks and embodiments come from the benchmark's definition.
3. **Rows.** Each new row is written whole and each existing row as a patch of only what changed (an
   alias is added with the full alias list). One `trained_on` row is written per training link, and
   one `results` row per cell. A results row has task, benchmark, suite, embodiment and optional
   perturbation as Term IRIs, plus trials, or `trials_reported=false`. A model that appears only in
   a table gets a row cited by its name in that table.
4. **Contested.** A new number for the same model, conditions and column as a number in an older
   paper produces a contested row (claim = the older row's `#evidence/0`, disputed_by = the new one).
   The comparison only covers rows in the model's standard setup, and skips a number an older paper
   itself reports.
5. **Writing.** The highlights go into `kdb/annotated/<id>.pdf`, which is registered with `annotates`
   = the paper's sha256. Then comes UpsertObjects: a dry run first, with refused rows dropped and
   logged, then the submit. okf-validate and okf-ground run on the rows just written, and the
   standing queries are refreshed.

Pages are never written by hand. Ingest changes no page: pages change only through okf-seed, for the
team ontology.

## Ask

The ask agent has no action tools. Its tools search the lake and keep their results small, with a
note saying what was left out:

| Tool | What it searches |
|---|---|
| `find` | names and aliases |
| `results` | by model and term labels, narrower terms included, grouped by benchmark / suite / embodiment / trials / perturbation |
| `training` | trained_on rows by model, dataset or role |
| `contested` | contested rows |
| `evidence` | a row's evidence entries, with paper, page and quote |
| `sql` | read-only SELECT |
| `terms` | ontology term labels |
| `analyses` | saved answers |

A history processor estimates every request and blanks the oldest tool results before the context
would overflow.

The answer is a list of claims, each with a row IRI and evidence indexes. The validator sends back a
claim whose row or evidence entry does not exist, or whose number is not a value of the cited row.
After the last retry it drops such claims. With none left, the program says the kDB does not contain
the answer. For each citation it prints the paper, page and quote or value.

* `--show` writes `out/show/ask<N>-<k>-<paper>-p<page>.png`: the region cut from the annotated copy,
  with the highlight and a red box around the bbox.
* `--save` writes an analyses row: question, answer, drew_on (the cited rows) and copies of the cited
  evidence. Its evidence is checked with okf-ground's own check before anything is written. After the
  write, okf-validate and okf-ground run on the row, and a failing row is reverted with
  RevertAction, so nothing is saved.

## Repair scripts

The reader and the naming rules improved while the library was being built. These scripts bring rows
written by an earlier version up to the current rules. Each one prints its plan first and changes the
lake only with logged actions (UpsertObjects or DeleteObjects with a reason, a dry run first):

| Script | What it does |
|---|---|
| `scripts/tables_pass.py [--replace] [--only <tables>] <ids>` | runs only the table step of ingest again (all tables, or the table slugs `--only` names); `--replace` deletes the results rows the new reading no longer produces, and the contested rows that name them |
| `scripts/training_pass.py <ids>` | runs only the training-sentence pass, adding trained_on rows (and dataset rows with a collection sentence) |
| `scripts/trials_pass.py [--apply]` | adds trials (and the sentence that states them) to results rows of papers ingested before ingest read trials sentences by code |
| `scripts/recontest.py [--apply]` | works out every paper's contested rows again from the stored results, with ingest's own rule |
| `scripts/curate.py [--apply]` | deletes model and dataset rows whose title is not a proper name, or that `curation.yaml` lists, and merges rows that are one thing (an acronym and its spelled-out name, the pairs in `curation.yaml`) |
| `scripts/findings.py <snapA> <snapB> <revA> <revB>` | drafts the findings report from the lake snapshots, the action log and git |
| `scripts/package.py <tag> <export> <zip>` | packs a submission: `git archive` of the tag plus the lake export, after checking every hash of the export |

## Submissions

### What Submission 1 holds

| Table | Rows | Notes |
|---|---|---|
| papers | 30 | every paper of the library except 2510.13626, which is not even registered |
| models | 114 | one row per model; aliases merged (ACT / Action Chunking with Transformers, MCIL, DiT, Eagle-2) |
| datasets | 11 | each with a collection term and the sentence that says how its data was collected |
| trained_on | 35 | 19 models on Open X-Embodiment, and BridgeData V2, DROID, LIBERO, CALVIN, Real Robot Benchmark |
| results | 1237 | LIBERO 409, CALVIN 382, SIMPLER 446; 60 with trials stated in the paper, the rest `trials_reported=false` |
| contested | 29 | a newer paper's number for the same model, conditions and column, different from the older paper's |
| analyses | 6 | 5 standing-query answers (perturbed-results has no rows until LIBERO-Plus is ingested) and 1 answer saved with `ask --save` |

okf-validate and okf-ground: 0 errors, 0 warnings. The question history is `history.sqlite`.

### What Submission 2 adds (one `kdb ingest kdb/papers/2510.13626.pdf`, lake snapshot 349 → 357)

| Table | Before → after | What the ingest wrote |
|---|---|---|
| papers | 30 → 31 | LIBERO-Plus (v3) |
| models | 114 → 118 | OpenVLA-OFT_w, OpenVLA-OFT_m, WorldVLA, RIPT-VLA; π0-FAST's description and class filled in |
| trained_on | 35 → 36 | OpenVLA-OFT_w fine-tuned on LIBERO (p.16) |
| results | 1237 → 1805 | 568 from Tables 1, 2 and 10: unperturbed LIBERO and 7 perturbations, per suite; Table 2's +PT row as OpenVLA-OFT_m, variant +PT |
| contested | 29 → 29 | none: every unperturbed number equals one an older paper reports; perturbed conditions are new |
| analyses | 6 → 7 | the perturbed-results standing query (558 rows) is new; libero-results now has 977 rows |

Only `kdb/annotated/2510.13626.pdf` changed in `kdb/`; `okf-diff kdb --git submission-1 submission-2` reports 116 pages unchanged.
okf-validate and okf-ground: 0 errors, 0 warnings. What changed and why: `reports/findings.md`.


* Submission 1: `uv run python scripts/build_library.py` (the 30 papers, oldest first), then
  `uv run kdb export "<synced Drive folder>"`. No row cites 2510.13626.
* Submission 2: `uv run kdb ingest kdb/papers/2510.13626.pdf`, then `kdb export`. The changes are
  listed with `okf-diff kdb --lake-config kdb.toml --snapshots <before> <after>` and
  `okf-diff kdb --git HEAD~1 HEAD`. The report is `reports/findings.md`.

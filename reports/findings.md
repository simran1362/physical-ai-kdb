# Findings: one ingest of LIBERO-Plus (arXiv 2510.13626)

`uv run kdb ingest kdb/papers/2510.13626.pdf` on the Submission 1 kDB · lake snapshot **349 → 357** · kDB `submission-1` → `submission-2`
· okf-validate and okf-ground: 0 errors, 0 warnings · every row below in [`findings-rows.md`](findings-rows.md) (made by `scripts/findings.py 349 357 submission-1 <commit>` from the lake and the action log)

## 1. What changed: 577 rows, 1 file

| Table | Change | Rows (IRI pattern) | Why |
|---|---|---|---|
| papers | +1 | `papers/2510.13626` | the paper, v3, with its PDF registered |
| models | +4 | `models/openvla-oft-w`, `openvla-oft-m`, `worldvla`, `ript-vla` | evaluated models not in the 30 papers; evidence: their list items on p.2 |
| models | ~1 | `models/pi0-fast` | description and model class (VLA) filled in; they were empty |
| trained_on | +1 | `trained-on/openvla-oft-w/libero` (fine-tuning) | p.16 "This model is trained from OpenVLA … on four LIBERO benchmark suites", in the OpenVLA-OFT_w list item |
| results | +80 | `results/2510.13626/table-1/<model>/standard/{original, camera-viewpoint, robot-initial-state, language-instruction, light-conditions, background-texture, sensor-noise, object-layout}` | Table 1 (p.3): 10 models, unperturbed LIBERO and 7 perturbations |
| results | +88 | `…/table-2/<model>/standard/<perturbation>` and `…/table-2/openvla-oft-m/pt-this-paper-s-method/…` | Table 2 (p.9): LIBERO-Plus benchmark, 10 models plus the paper's +PT row, 7 perturbations and the Total (`perturbation`) |
| results | +400 | `…/table-10/…` (7 models), `…/table-10-continued-2/…` (π0, π0-FAST, RIPT-VLA) | Table 10 (pp.31–32): every model × suite (Spatial, Object, Goal, Long, Avg) × 8 columns |
| analyses | +1 | `analyses/standing/perturbed-results` | the standing query had no rows before; now 558 |
| analyses | ~1 | `analyses/standing/libero-results` | 409 → 977 LIBERO rows |
| contested | 0 | | see §3 |

- 📎 **Media:** `2510.13626.pdf` (sha `661de08e…`) and its annotated copy (`efc12867…`), which highlights every cited passage.
- 📄 **Pages:** `okf-diff kdb --git submission-1 submission-2` → 1 file changed (`kdb/annotated/2510.13626.pdf`), **116 pages unchanged** (byte-identical). No result rows from older papers changed (0 updated, 0 deleted).
- 🧪 **Conditions:** every results row has benchmark LIBERO and embodiment Franka Panda. Table 1 "Original" has suite LIBERO and no perturbation. All other columns have suite LIBERO-Plus (or the LIBERO suite of the Table 10 row) plus one perturbation term. `trials_reported=false` for all 568: the paper gives no trial count per number.

## 2. Claims the new paper contradicts or supersedes

**a. Same conditions (unperturbed LIBERO, standard model).** Every Table 1 "Original" number for a model already in the kDB equals a number an older paper reports. LIBERO-Plus re-reports those numbers rather than measuring new ones, so it contradicts no older row. Where older papers already disagree, it takes one side:

| Model | LIBERO-Plus (T1, p.3) | Older sources (paper, page, value) | Effect |
|---|---|---|---|
| OpenVLA | 76.5 | OpenVLA 2406.09246 p.37: 76.5 · SimpleVLA-RL 2509.09674 p.10: 76.5 | agrees |
| OpenVLA-OFT | 97.1 | OFT 2502.19645 p.23 (Table XV): 97.1 · **SimpleVLA-RL p.10: 91.0** | sides with the OFT paper; the OFT/SimpleVLA-RL disagreement stays contested (`contested/2509.09674/table-2/openvla-oft/standard/avg/vs/2502.19645`) |
| π0 | 94.2 | OFT p.6 (Table I): 94.2 · SimpleVLA-RL p.10: 94.2 | agrees |
| π0-FAST | 85.5 | OFT p.6: 85.5 · SimpleVLA-RL p.10: 85.5 | agrees |
| UniVLA | 95.2 | UniVLA 2505.06111 p.10 (Table 4): 95.2 · SimpleVLA-RL p.10: 95.2 | agrees |
| NORA | 87.9 | NORA 2504.19854 p.9: **NORA-Long 87.9**, NORA 73.9 · SimpleVLA-RL p.10: 87.9 | ⚠ "Nora" carries NORA-Long's number; filed under NORA as printed. The NORA/SimpleVLA-RL rows on the four suites are already contested |

**b. Superseded / qualified: high LIBERO scores do not survive perturbation.** The older rows (95–97% for OFT, π0, UniVLA) were measured on unperturbed LIBERO. LIBERO-Plus Table 2 (p.9) measures the same models under 7 perturbations:

```
Total under perturbation:  OFT 69.6 · RIPT-VLA 68.4 · OFT_m 67.9 · π0-FAST 61.6 · π0 53.6 · UniVLA 42.9 · NORA 39.0 · WorldVLA 25.0 · OpenVLA 15.6
Camera viewpoint:          OpenVLA 0.8 · WorldVLA 0.1 · UniVLA 1.8 · NORA 2.2 · π0 13.8   (π0-FAST 65.1, OFT 56.4)
Robot initial state:       π0 6.0 · OpenVLA 3.5 · OFT_m 21.7   (best: UniVLA 46.2)
```

- **Qualifies:** the reading of LIBERO as nearly solved (SimpleVLA-RL 99.1, OFT 97.1 in `libero-results`). These rows have different conditions (another suite and a perturbation term), so they are filed next to the old rows, not over them, and they are not contested.
- **New claim:** training on the paper's perturbed data (+PT, from OpenVLA-OFT_m) raises the Total from 67.9 to **79.5** and camera from 55.6 to **92.8** (`…/table-2/openvla-oft-m/pt-this-paper-s-method/…`).

**c. Discrepancies inside the paper**, which a reader of the kDB will see as two numbers:
- **Table 1 vs Table 2:** different numbers for the same model and perturbation (OFT camera 59.7 vs 56.4). Table 1 is the analysis study (§2); Table 2 is the benchmark built from it after filtering and balancing tasks (§6.1).
- **Table 2 vs Table 10 Avg**, same benchmark:
  - OpenVLA-OFT_w robot 38.7 vs 38.6
  - π0 layout 68.9 vs 68.8
  - RIPT-VLA language 77.6 vs 77.5, light 88.4 vs 88.3

  Both are stored as printed, under their own tables.
- **Text vs table:** p.8 says the +PT total is "79.6%"; Table 2 prints 79.5 (stored).

## 3. Contested rows: none written (29 before and after)

The contest rule matches a newer number to an older paper's number for the same model, conditions (benchmark, suite, perturbation, embodiment, trials) and column, standard variant. It skips a value the older paper itself reports.
- Table 1 "Original" (§2a): every value equals an older paper's number, so all are skipped.
- Tables 1, 2 and 10 perturbation columns: no older row has a LIBERO-Plus suite or a perturbation term, so nothing matches.
- New models (OFT_w, OFT_m, WorldVLA, RIPT-VLA): no older rows to compare against.

`scripts/recontest.py` after the ingest: 0 to add, 0 to delete. The 29 contested rows of Submission 1 are unchanged.

## 4. Not stored, and why

- **OpenVLA-OFT_m → LIBERO:** the reader quoted p.2 "(trained on all 4 suites)", which does not name the dataset, so the link was dropped.
- **The paper's 20,000-trajectory training set (App. D)** is not a dataset row: the sentence that says how it was collected (p.20) is in the appendix, which the facts reader does not read.
- **Table 10 per-suite "Ours" rows (p.32):** that page's caption names no baseline. Table 2 holds their averages.
- **Tables 6 and 7:** checkpoint addresses and task counts, not results.
- **Table 8 (p.23):** success under pairs of perturbations. Its rows and columns are perturbations, not models, so no row could name a model and none was written.

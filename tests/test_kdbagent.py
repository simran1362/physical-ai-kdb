"""Offline tests of the kDB agent's own parts: the PDF table reader, term and name resolution, the ask
validator with a scripted model, and the question history. They read the real papers in kdb/papers
and the real ontology, and never call a model server."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kdbagent import ask, history, ingest, pdfread
from kdbagent.entities import clean_name, slug
from kdbagent.terms import load_terms

ROOT = Path(__file__).resolve().parents[1]
KDB = ROOT / "kdb"
PAPERS = KDB / "papers"
needs_papers = pytest.mark.skipif(not (PAPERS / "2502.19645.pdf").exists(), reason="the library is not downloaded")


# --- the table reader ---

@needs_papers
def test_one_caption_over_several_blocks_is_one_table_in_parts():
    """OpenVLA-OFT prints Table I in three blocks, each a different setup, beside the caption of Table II.
    All three are parts of Table I, each with the heading printed above it."""
    import pdfplumber

    with pdfplumber.open(PAPERS / "2502.19645.pdf") as doc:
        found = pdfread.tables_of(doc.pages[5], 6)
    parts = [(t.label.upper(), t.part) for t in found]
    assert parts[:3] == [("TABLE I", 1), ("TABLE I", 2), ("TABLE I", 3)]
    assert "wrist camera" in found[2].part_heading
    ours = [r for r in found[0].rows if "OpenVLA-OFT" in r.label]
    assert [ours[0].values[c].text for c in found[0].columns] == ["96.2", "98.3", "96.2", "90.7", "95.3"]


def test_cell_values_are_strict():
    assert pdfread.cell_value("78.3 ± 1.1%") == "78.3"
    assert pdfread.cell_value("0.880(.032)") == "0.880"
    assert pdfread.cell_value("OpenVLA") is None
    assert pdfread.cell_value("[6]") is None


# --- terms and names ---

def test_terms_resolve_paper_wording():
    terms = load_terms(KDB)
    r = lambda label, kind, root="robotics": (terms.resolve(label, kind, root) or "").rsplit("/", 1)[-1]
    assert r("LIBERO-10", "benchmarks") == "libero-long"
    assert r("Spatial", "benchmarks") == "libero-spatial"
    assert r("ABC→D", "benchmarks") == "calvin-abc-d"
    assert r("Visual Matching", "benchmarks") == "simpler-visual-matching"
    assert r("Franka", "embodiments") == "franka-panda"
    assert r("Teleoperation", "collection", "datasets") == "teleoperation"
    # narrower terms are included in a search by a broad term
    pp = terms.resolve("pick-and-place", "tasks", "robotics")
    assert any(i.endswith("/move-near") for i in terms.narrower(pp))


def test_names():
    assert clean_name("OpenVLA [6] (fine-tuned)") == "OpenVLA"
    assert clean_name("Ours*") == "Ours"
    assert slug("π0-FAST") == "pi0-fast"


def test_quotes_must_name_their_entity():
    assert ingest.names_in("We train OpenVLA on 970k episodes.", ["OpenVLA"])
    assert not ingest.names_in("We train our model on 970k episodes.", ["OpenVLA"])
    terms = load_terms(KDB)
    assert ingest.collection_supported(terms, "teleoperation", "collected by human teleoperators with a VR headset")
    assert not ingest.collection_supported(terms, "teleoperation", "a dataset of 76k trajectories")


# --- ask: the validator, with a scripted model ---

class FakeTools:
    def __init__(self, rows):
        self.rows = rows

    def get_object(self, iri):
        return self.rows.get(iri)


ROW = "https://data.aegean.ai/vla/test/results/2406.09246/table-1/openvla/standard/libero-long"
ROWS = {ROW: {"iri": ROW, "value": 53.7, "metric": "success rate (%)", "title": "OpenVLA on LIBERO-Long",
              "evidence": [{"sha256": "0" * 64, "page": 3, "value": "53.7", "bbox": [1, 2, 3, 4]}]}}


def scripted(*answers):
    calls = {"n": 0}

    def respond(messages, info: AgentInfo) -> ModelResponse:
        out = answers[min(calls["n"], len(answers) - 1)]
        calls["n"] += 1
        return ModelResponse(parts=[TextPart(json.dumps(out))])

    return FunctionModel(respond), calls


def run_scripted(*answers):
    model, calls = scripted(*answers)
    agent = ask.make_agent(model)
    deps = ask.AskDeps(FakeTools(ROWS), load_terms(KDB), 16384)
    return agent.run_sync("q", deps=deps).output, calls


def test_ask_sends_back_a_number_the_row_does_not_hold():
    bad = {"answerable": True, "claims": [{"text": "OpenVLA reaches 76.5% on LIBERO-Long.", "object": ROW, "evidence": [0]}]}
    good = {"answerable": True, "claims": [{"text": "OpenVLA reaches 53.7% on LIBERO-Long.", "object": ROW, "evidence": [0]}]}
    out, calls = run_scripted(bad, good)
    assert calls["n"] == 2 and out.claims[0].text.startswith("OpenVLA reaches 53.7")


def test_ask_drops_bad_claims_after_the_last_retry_and_refuses():
    bad = {"answerable": True, "claims": [{"text": "OpenVLA reaches 76.5%.", "object": ROW, "evidence": [5]}]}
    out, _ = run_scripted(bad, bad, bad, bad, bad)
    assert not out.answerable and not out.claims


def test_ask_accepts_a_refusal():
    out, calls = run_scripted({"answerable": False, "claims": [], "note": "no paper reports this"})
    assert calls["n"] == 1 and not out.answerable


def test_claim_numbers_ignore_model_names():
    assert ask._claim_numbers("π0 and RT-2 reach 94.2 on 7B") == {94.2}


# --- the history ---

def test_history_records_and_filters_by_paper(tmp_path):
    a = ask.Answer(answerable=True, claims=[ask.Claim(text="OpenVLA reaches 53.7%.", object=ROW, evidence=[0])])
    asked = ask.Asked("How well does OpenVLA do on LIBERO-Long?", a,
                      [{"claim": 0, "row": ROW, "index": 0, "paper": "2406.09246", "page": 3, "quote": None,
                        "value": "53.7", "sha256": "0" * 64, "bbox": [1, 2, 3, 4]}],
                      {"requests": 2, "input_tokens": 100, "output_tokens": 20}, json.dumps([]), [])
    db = tmp_path / "history.sqlite"
    n = history.record(db, asked, "test-model", "abc123", False, 42, ask.answer_text(a))
    assert n == 1
    assert "53.7" in history.listing(db, paper="2406.09246")
    assert "no earlier answer cites" in history.listing(db, paper="2510.13626")


def test_usable_names_and_acronyms():
    from kdbagent.entities import acronym, usable_name

    for bad in ["policies", "separate policies", "6 state-of-the-art methods", "CNN-based diffusion policy",
                "P ACK N ET", "conditional sequence-to-sequence variational autoencoder"]:
        assert not usable_name("model", bad), bad
    for good in ["Diffusion Policy", "π0", "OpenVLA-OFT", "RT-2-PaLI-X", "Octo-Base", "ER"]:
        assert usable_name("model", good), good
    assert not usable_name("dataset", "robot demonstration data")
    assert usable_name("dataset", "Open X-Embodiment") and usable_name("dataset", "LIBERO-90")
    assert acronym("Action Chunking with Transformers") == "ACT"
    assert acronym("multi-context imitation learning") == "MCIL"
    assert acronym("OpenVLA") == ""


def test_rows_grouped_under_model_headings():
    """LIBERO-Plus Table 10 prints each model's name above its rows Spatial, Object, Goal, Long and Avg."""
    from kdbagent import pdfread
    from kdbagent.ingest import candidate_tables, table_slug

    pdf = ROOT / "kdb" / "papers" / "2510.13626.pdf"
    pages = pdfread.read_pages(pdf, [31, 32])
    t31 = pages[0][2][0]
    labels = [r.label for r in t31.numeric_rows()]
    assert labels[0] == "OpenVLA / Spatial" and labels[5] == "OpenVLA-OFT / Spatial" and labels[9] == "OpenVLA-OFT / Avg"
    assert all("OpenVLA" not in v for v in t31.columns.values())
    t32 = pages[1][2][0]
    rows = t32.numeric_rows()
    assert rows[0].label == "π 0 / Spatial" and rows[0].grouped  # its heading is at the foot of the page before
    assert rows[5].label.endswith("/ Spatial") and rows[10].label == "RIPT-VLA / Spatial"
    slugs = [table_slug(t) for t in candidate_tables(pdfread.read_pages(pdf))]
    assert "table-1" in slugs and "table-2" in slugs  # perturbation columns, no "LIBERO" printed
    assert "table-10" in slugs and "table-10-continued-2" in slugs


def test_wide_table_with_drop_rows_is_one_table_and_charts_are_not_tables():
    """LIBERO-Plus Table 1 prints a row of drops ("↓ 72.1") under each score; the arrows are not row labels, so
    the table is not cut in two at the gutter. Its page-20 chart (axis ticks 100, 80, 60, ...) is no table."""
    from kdbagent import pdfread
    from kdbagent.ingest import candidate_tables

    pdf = ROOT / "kdb" / "papers" / "2510.13626.pdf"
    (_, _, tables), = pdfread.read_pages(pdf, [3])
    assert len(tables) == 1 and len(tables[0].columns) == 8
    assert [c for c in tables[0].numeric_rows()[0].values] == [f"c{i}" for i in range(1, 9)]
    tids = [t.tid for t in candidate_tables(pdfread.read_pages(pdf))]
    assert "p20-t1" not in tids


def test_training_from_another_models_weights_is_fine_tuning():
    terms = load_terms(KDB)
    q = "This model is trained from OpenVLA with the official OFT hyperparameters on four LIBERO benchmark suites"
    assert ingest.role_supported(terms, "pretraining", q) == "fine-tuning"
    assert ingest.role_supported(terms, "fine-tuning", q) == "fine-tuning"
    # trained on data, from scratch or from demonstrations, stays pretraining
    q2 = "RT-1-X, also trained on the same Open-X-Embodiment dataset [11]"
    assert ingest.role_supported(terms, "pretraining", q2) == "pretraining"
    q3 = "Octo is a transformer-based policy pretrained on 800k diverse robot episodes from the Open X-Embodiment dataset [67]."
    assert ingest.role_supported(terms, "pretraining", q3) == "pretraining"
    assert ingest.FROM_BASE.search("the policy is trained from scratch on BridgeData V2") is None


@pytest.mark.skipif(not (PAPERS / "2510.13626.pdf").exists(), reason="the new paper is not downloaded")
def test_this_model_is_the_model_its_list_item_names():
    from kdbagent.evidence import Evidence
    ev = Evidence(PAPERS / "2510.13626.pdf", "x")
    q = "This model is trained from OpenVLA with the official OFT hyperparameters on four LIBERO benchmark suites"
    assert ingest.referent(ev, 16, q) == "OpenVLA-OFT_w"
    assert ingest.referent(ev, 16, "Unlike suite-specific training, this model is jointly trained across all four LIBERO suites") == "OpenVLA-OFT_m"
    # a quote that names its model keeps it
    assert ingest.referent(ev, 16, "OpenVLA is pre-trained on the Open X-Embodiment (OpenX) dataset") is None


@pytest.mark.skipif(not (PAPERS / "2510.13626.pdf").exists(), reason="the new paper is not downloaded")
def test_ours_row_of_a_benchmark_paper_names_the_caption_baseline():
    pages = pdfread.read_pages(PAPERS / "2510.13626.pdf")
    t = next(t for _, _, ts in pages for t in ts if t.label == "Table 2")
    assert ingest.BASELINE.search(t.caption).group(1) == "OpenVLA-OFT_m"
    assert ingest.PT_TAG.search(t.caption).group(1).replace(" ", "") == "+PT"
    assert ingest.OURS_ROW.fullmatch(t.numeric_rows()[-1].label.strip())

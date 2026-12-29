"""Offline unit tests for benchmark loader helpers and response parsers."""

from __future__ import annotations

from PIL import Image

from data_prep.loaders import _balanced_select, _chunk_and_score_text, _map_vizwiz_row
from inference.prompts import parse_p_true, parse_verbalized_confidence


def test_chunk_and_score_text_returns_ranked_evidence():
    ctx = (
        "Albert Einstein was born in Ulm in 1879. "
        "He developed the theory of relativity in Switzerland. "
        "The weather in Rome is warm during summer months. "
        "Bananas are rich in potassium and dietary fiber."
    )
    items = _chunk_and_score_text("Where was Albert Einstein born?", ctx, doc_prefix="sq", max_chunks=3)
    assert len(items) == 3
    assert all(i.modality == "text" and i.retrieval_score >= 0.0 for i in items)
    assert "Einstein" in items[0].text
    assert items[0].retrieval_score >= items[1].retrieval_score >= items[2].retrieval_score


def test_balanced_select_handles_exact_split_and_determinism():
    ans = [f"a{i}" for i in range(20)]
    unans = [f"u{i}" for i in range(20)]
    s1 = _balanced_select(ans, unans, max_samples=10, seed=42, balanced=True)
    s2 = _balanced_select(ans, unans, max_samples=10, seed=42, balanced=True)
    assert s1 == s2
    assert len(s1) == 10
    assert sum(1 for x in s1 if x.startswith("a")) == 5
    assert sum(1 for x in s1 if x.startswith("u")) == 5


def test_map_vizwiz_row_builds_multimodal_pair(tmp_path):
    img = Image.new("RGB", (32, 32), color=(100, 150, 200))
    row_ans = {
        "id": 7,
        "filename": "viz_7.jpg",
        "image": img,
        "question": "What book is this?",
        "answers": ["dog years", "unanswerable", "dog years"],
        "answer_type": "other",
        "answerable": 1,
        "blip_caption_beam_5": "a book on a table",
    }
    s_ans = _map_vizwiz_row(row_ans, tmp_path)
    assert not s_ans.is_unanswerable
    assert s_ans.ground_truth_answers == ["dog years"]
    assert len(s_ans.evidence) == 2
    assert s_ans.evidence[0].modality == "figure"
    assert s_ans.evidence[1].modality == "text"

    row_unans = dict(row_ans, id=8, filename="viz_8.jpg", answerable=0, answer_type="unanswerable")
    s_unans = _map_vizwiz_row(row_unans, tmp_path)
    assert s_unans.is_unanswerable
    assert s_unans.ground_truth_answers == []


def test_response_parsers():
    assert parse_verbalized_confidence("85") == 85.0
    assert parse_verbalized_confidence("Confidence: 72.5%") == 72.5
    assert parse_verbalized_confidence("no number here") is None
    assert parse_p_true("True") == 1.0
    assert parse_p_true("False.") == 0.0
    assert parse_p_true("0.8") == 0.8
    assert parse_p_true("maybe") is None

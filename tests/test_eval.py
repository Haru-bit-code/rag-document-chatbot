import json
from pathlib import Path

from docchat.loader import load_pdf
from eval.metrics import first_relevant_rank, hit_rate, is_relevant, mrr, sign_test

ROOT = Path(__file__).resolve().parent.parent


def test_metrics():
    ranks = [1, 3, None, 11]
    assert hit_rate(ranks, 1) == 0.25
    assert hit_rate(ranks, 4) == 0.5
    assert mrr(ranks, 10) == (1 + 1 / 3) / 4
    assert first_relevant_rank(["no", "has the ﬁ-\neld here"], ["field here"]) == 2


def test_sign_test():
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 5) == 1.0
    assert sign_test(6, 0) == 2 / 64


def test_every_eval_question_is_answerable_from_the_sample_paper():
    lines = (ROOT / "eval" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines]
    chunks = load_pdf(ROOT / "data" / "2604.24835v1.pdf")
    assert 30 <= len(questions) <= 50
    assert len({q["id"] for q in questions}) == len(questions)
    for q in questions:
        assert any(is_relevant(c.text, q["evidence"]) for c in chunks), q["id"]

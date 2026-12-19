from __future__ import annotations

from src.datasets.feverous_loader import load_feverous


def test_flexible_feverous_loader() -> None:
    claims = load_feverous("tests/fixtures/feverous_mini.jsonl")
    assert len(claims) == 6
    assert {claim.label for claim in claims} == {"SUPPORTS", "REFUTES", "NEI"}
    gamma = next(claim for claim in claims if claim.claim_id == "m6")
    assert gamma.page_id == "Gamma page"
    assert gamma.table_id == "Gamma page:table:2"
    assert gamma.metadata["evidence_pages"] == ["Gamma page"]
    delta = next(claim for claim in claims if claim.claim_id == "m7")
    assert delta.page_id == "Delta page"

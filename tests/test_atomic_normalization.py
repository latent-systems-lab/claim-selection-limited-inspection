from __future__ import annotations

from conftest import make_artifact
from src.llm.parse_outputs import parse_artifact


def test_single_claim_unit_becomes_one_atom(pool) -> None:
    artifact = make_artifact(pool, [{"unit_id": "U1", "claim_ids": [pool.claims[0].claim_id], "claim_text": "x"}])
    _, atoms = parse_artifact(artifact, pool)
    assert len(atoms) == 1
    assert atoms[0].is_traceable


def test_multi_claim_unit_becomes_multiple_atoms(pool) -> None:
    ids = [pool.claims[0].claim_id, pool.claims[1].claim_id]
    artifact = make_artifact(pool, [{"unit_id": "U1", "claim_ids": ids, "claim_text": "x"}])
    _, atoms = parse_artifact(artifact, pool)
    assert len(atoms) == 2
    assert all(atom.is_merged_source_unit for atom in atoms)


def test_invalid_claim_id_is_out_of_pool(pool) -> None:
    artifact = make_artifact(pool, [{"unit_id": "U1", "claim_ids": ["UNKNOWN"], "claim_text": "x"}])
    _, atoms = parse_artifact(artifact, pool)
    assert atoms[0].is_out_of_pool and not atoms[0].is_traceable


def test_missing_claim_id_is_invalid(pool) -> None:
    artifact = make_artifact(pool, [{"unit_id": "U1", "claim_text": "x"}])
    parsed, atoms = parse_artifact(artifact, pool)
    assert parsed[0].parse_status == "invalid_no_claim_id"
    assert atoms[0].is_out_of_pool

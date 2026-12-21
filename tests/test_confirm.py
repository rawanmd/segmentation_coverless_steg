"""Pre-freeze design checks using synthetic losses only."""
import json
import pytest

from validation import confirm
from validation.decision import METHODS, N_POOLS, decide, interval_rank, precision


def rows(n_wins):
    return [{m: (1 if i < n_wins else 3) if m == "S1" else 2 for m in METHODS} for i in range(N_POOLS)]


def test_precision_and_simultaneous_decision_boundary():
    assert interval_rank(4) == 0
    assert interval_rank(N_POOLS) == 5
    assert precision(24, 512)["strict_wins_required"] == 20
    assert decide(rows(19))["recommendation"] == "Inconclusive"
    result = decide(rows(20))
    assert result["recommendation"] == "S1"
    assert len(result["paired"]) == 21
    assert result["not_defeated"] == ["S1"]
    assert result["practical_equivalence"] == "Unknown"
    tied = rows(24)
    for row in tied:
        row["W2"] = row["S1"]
    assert decide(tied)["recommendation"] == "Inconclusive"
    assert decide(tied)["not_defeated"] == ["S1", "W2"]


def test_incomplete_or_invalid_design_aborts():
    with pytest.raises(ValueError):
        decide(rows(24)[:-1])
    invalid = rows(21)
    invalid[-1]["S1"] = 801
    with pytest.raises(ValueError):
        decide(invalid)


def test_no_overwrite_or_unfrozen_run(tmp_path, monkeypatch):
    lock = tmp_path / "freeze.json"
    monkeypatch.setattr(confirm, "LOCK", lock)
    monkeypatch.setattr(confirm, "contract", lambda: {"checked": "now"})
    with pytest.raises(FileNotFoundError):
        confirm.verify()
    confirm.save(lock, {"contract": {"checked": "then"}})
    with pytest.raises(FileExistsError):
        confirm.freeze()
    with pytest.raises(FileExistsError):
        confirm.save(lock, {})
    with pytest.raises(ValueError, match="changed"):
        confirm.verify()
    assert json.loads(lock.read_text())["contract"]["checked"] == "then"


def test_fixed_specs_and_missing_checkpoint(tmp_path):
    specs = confirm.specs()
    assert tuple(specs) == METHODS
    for spec in specs.values():
        if spec.needs_fit:
            assert spec.edges is not None
    assert any("Missing checkpoint" in s for s in confirm.preflight(tmp_path / "missing.pth"))
    assert not list(tmp_path.iterdir())


def test_first_complete_only(tmp_path, monkeypatch):
    monkeypatch.setattr(confirm, "ROOT", tmp_path)
    for attempt in ("run01", "run02", "run03"):
        (tmp_path / attempt).mkdir()
    for attempt in ("run02", "run03"):
        (tmp_path / attempt / "complete.json").write_text("{}")
    assert confirm.first_complete() == tmp_path / "run02" / "complete.json"
    with pytest.raises(ValueError, match="completed run"):
        confirm.export({}, tmp_path / "missing", tmp_path / "run04")
    with pytest.raises(ValueError, match="first complete"):
        confirm.score({}, tmp_path / "run03")
    monkeypatch.setattr(confirm, "provenance", lambda: {"expected": 1})
    (tmp_path / "run02" / "complete.json").write_text('{"provenance":{}}')
    with pytest.raises(ValueError, match="Incomplete receipt"):
        confirm.score({}, tmp_path / "run02")

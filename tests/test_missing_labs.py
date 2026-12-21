"""Missing labs must read as 'not assessed', never as a normal default."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from pydantic import ValidationError

import api_server as api


@pytest.fixture(autouse=True)
def no_kb(monkeypatch):
    monkeypatch.setattr(api, "_screen_ddis", lambda names: [])


def run(drugs, **labs):
    req = api.PatientRegimen(patient_ref="t1", drugs=drugs, purpose="research",
                             consent_affirmed=True, labs=api.Labs(**labs))
    return api._analyze(req)


def titles(out):
    return [r.get("harm_proposition", "") for r in out["recommendations"]["selected_alerts"]]


def test_labs_default_to_none():
    L = api.Labs()
    assert (L.potassium, L.baseline_qtc, L.albumin, L.bilirubin, L.inr,
            L.ascites, L.encephalopathy) == (None,) * 7


def test_child_pugh_not_scored_when_incomplete():
    assert api._child_pugh_from_labs(api.Labs(albumin=2.0, bilirubin=4.0)) is None
    out = run(["metformin"], albumin=2.0, bilirubin=4.0)
    assert any("Child-Pugh not assessed" in x for x in out["reasoning_log"])
    assert not any("Child-Pugh C" in x for x in out["reasoning_log"])


def test_child_pugh_scored_when_complete():
    full = dict(albumin=2.0, bilirubin=4.0, inr=2.5, ascites=3, encephalopathy=3)
    assert api._child_pugh_from_labs(api.Labs(**full)) == (15, "C")
    assert any("Child-Pugh C" in x for x in run(["metformin"], **full)["reasoning_log"])


def test_qt_drug_without_baseline_is_flagged_not_assumed():
    out = run(["amiodarone"])
    assert any("not assessed" in x for x in out["reasoning_log"])
    assert not any("P(tox)" in x for x in out["reasoning_log"])
    assert "QT risk not assessed (baseline QTc missing)" in titles(out)


def test_qt_with_baseline_and_no_potassium_still_scores():
    out = run(["amiodarone"], baseline_qtc=470)
    assert any("P(tox)" in x for x in out["reasoning_log"])
    assert any("potassium not provided" in x for x in out["reasoning_log"])


def test_no_qt_drug_no_qt_output():
    out = run(["metformin"])
    assert not any("QT" in x for x in out["reasoning_log"])


@pytest.mark.parametrize("bad", [dict(potassium=0), dict(baseline_qtc=50),
                                 dict(ascites=0), dict(inr=-1), dict(albumin=99)])
def test_implausible_labs_rejected(bad):
    with pytest.raises(ValidationError):
        api.Labs(**bad)

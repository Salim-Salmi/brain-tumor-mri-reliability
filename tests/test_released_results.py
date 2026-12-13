"""Regression checks against the released results (no images or model weights needed)."""
import os, pickle, subprocess, sys
import numpy as np, pandas as pd, pytest
from conftest import REPO
from mri_reliability.failure_detection import auroc_err


@pytest.mark.parametrize("ds,tag", [("combined", "resnet18_s0"), ("sartaj", "resnet18_s1")])
def test_msp_auroc_recomputed_from_released_signals(ds, tag):
    a = os.path.join(REPO, "results", ds, "analysis")
    raw = pickle.load(open(f"{a}/signals_{tag}.pkl", "rb"))["raw"]
    msp = np.concatenate([raw["cal"]["msp"], raw["test"]["msp"]]); err = np.concatenate([raw["cal"]["err"], raw["test"]["err"]])
    fd = pd.read_csv(f"{a}/failure_detection.csv")
    want = fd[(fd.tag == tag) & (fd.score == "msp")].auroc.iloc[0]
    assert np.isclose(auroc_err(msp, err), want, atol=1e-12)


def test_released_scores_match_signals():
    z = np.load(os.path.join(REPO, "results/combined/scores/resnet18_s0_test.npz"))
    raw = pickle.load(open(os.path.join(REPO, "results/combined/analysis/signals_resnet18_s0.pkl"), "rb"))["raw"]["test"]
    p = np.exp(z["logits_clean"] - z["logits_clean"].max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    assert np.array_equal(z["y"], raw["y"]) and np.allclose(1 - p.max(1), raw["msp"], atol=1e-6)


@pytest.mark.parametrize("script,expected", [("verify_numbers", "67/67 OK"), ("verify_numbers_v2", "22/22 OK")])
def test_manuscript_numbers_trace_to_released_files(script, expected, tmp_path):
    out = subprocess.run([sys.executable, "-I", f"scripts/{script}.py"], cwd=REPO, capture_output=True, text=True)
    assert expected in out.stdout, out.stdout + out.stderr

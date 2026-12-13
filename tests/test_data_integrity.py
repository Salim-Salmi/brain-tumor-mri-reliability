import os, numpy as np, pandas as pd, pytest
from conftest import load_script, REPO


def test_union_find_groups():
    UF = load_script("data_prep").UF
    uf = UF(6); uf.union(0, 1); uf.union(1, 2); uf.union(4, 5)
    assert len({uf.find(i) for i in range(6)}) == 3 and uf.find(2) == uf.find(0)


@pytest.mark.parametrize("ds", ["sartaj", "combined"])
def test_released_split_has_no_group_crossing_partitions(ds):
    m = pd.read_csv(os.path.join(REPO, "results", ds, "data", "manifest.csv"))
    assert (m.groupby("group").partition.nunique() == 1).all()
    assert set(m.partition.dropna()) <= {"train", "val", "cal", "test", "excluded_conflict"}


def test_verify_data_reports_missing_files(tmp_path):
    v = load_script("verify_data")
    man = tmp_path / "m.csv"
    pd.DataFrame({"path": ["a.jpg"], "md5_bytes": ["0" * 32]}).to_csv(man, index=False)
    n, missing, bad = v.verify(str(tmp_path), str(man))
    assert n == 1 and missing == ["a.jpg"] and bad == []

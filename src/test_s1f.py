"""Stage 1f unit tests: write guard, strict v2 reads, ms5/cnt5 formatting, name_type parity with stage 0.
Run: .venv-llm/bin/python -I src/test_s1f.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["RT_VERSION"] = "v2"
import common_s1
from common_s1 import *


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


def test_guard_write():
    for bad in (f"{ROOT}/results/x.md", f"{ROOT}/data/features/a.npy", f"{ROOT}/data/processed/a.parquet"):
        assert raises(RuntimeError, guard_write, bad), bad
    ok = f"{ROOT}/results/v2/x.md"
    assert guard_write(ok) == ok


def test_pread_strict():
    old = common_s1.PROC
    try:
        with tempfile.TemporaryDirectory() as d:
            common_s1.PROC = d
            for n in sorted(REQUIRE_V2):
                assert raises(FileNotFoundError, common_s1.pread, n), n
            assert common_s1.pread("splits.parquet") == f"{PROC_V1}/splits.parquet"
    finally:
        common_s1.PROC = old
    assert common_s1.pread("molecules.parquet") == f"{common_s1.PROC}/molecules.parquet"


def test_ms5_cnt5():
    assert ms5([9, 1, 2, 3, 4]).startswith("2.500 ± 1.291 [5-split 3.800]"), ms5([9, 1, 2, 3, 4])
    assert ms5([1, 2, 3]) == "2.000 ± 1.000"
    assert cnt5([-1, 1, 1, -1, 1]) == "3/4 (3/5)"
    assert cnt5(np.array([1, -1, -1, -1, -1]), better=lambda x: x < 0) == "4/4 (4/5)"


def test_name_type_parity():
    m = pd.read_parquet(f"{PROC}/molecules.parquet")
    m = m[m["name"].notna()]
    assert len(m) > 1000
    bad = [(n, a, b) for n, a, b in zip(m["name"], m["name"].map(name_type), m["name_type_v1"]) if a != b]
    assert not bad, bad[:5]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
    print("ALL STAGE 1F TESTS PASSED")

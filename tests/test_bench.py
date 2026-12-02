import hashlib
from collections import Counter
from lipogram import bench

def test_select_bench_is_stratified_and_deterministic():
    rows = bench.eval_rows()
    sel = bench.select_bench(rows)
    assert sel == bench.select_bench(rows) and len(sel) == 100 and len({r["id"] for r in sel}) == 100
    kinds = Counter(r["kind"] for r in sel)
    assert kinds == {"phrases": 60, "paragraphes": 25, "pieges": 15}
    assert set(Counter(r["genre"] for r in sel if r["kind"] == "phrases").values()) == {12}
    assert set(Counter(r["genre"] for r in sel if r["kind"] == "paragraphes").values()) == {5}
    assert all(r in rows for r in sel)                               # identical to the frozen rows
    assert [r["kind"] for r in sel] == sorted((r["kind"] for r in sel), key=["phrases", "paragraphes", "pieges"].index)

BENCH_SHA256 = "366a61f7835665a0fd8255d452e583b9c6b8d89e8f837fcf22b38dd86f887908"

def test_bench_file_is_frozen():
    assert hashlib.sha256(bench.BENCH_FILE.read_bytes()).hexdigest() == BENCH_SHA256
    assert bench.load_bench() == bench.select_bench(bench.eval_rows())

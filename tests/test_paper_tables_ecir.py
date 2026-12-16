from cdm.paper_tables import DATASETS
from cdm.paper_tables_ecir import calibration_table, triplet_table


def test_triplet_table_hides_dl20_dl22_and_marks_only_the_best_reference():
    scores = [("bm25", 0.4), ("jev-joint", 0.6), ("jev-isolated", 0.5)]
    cells = {(s, d): (v, False) for d, _ in DATASETS for s, v in scores}
    tex = triplet_table(cells)
    assert "DL19 & DL21 & DL23 & COVID" in tex
    assert "DL20" not in tex.split("\\label")[1]
    assert "whether the passage answers the query" in tex
    assert ";" not in tex.split("\\label")[0]
    jev_isolated = next(line for line in tex.splitlines() if "isolated" in line and "\\jev" in line)
    assert "\\underline" not in jev_isolated  # references: only the best is marked
    assert "\\textbf{60.0}" in tex


def test_calibration_table_short_names_and_grey_reranker_values():
    dl = ["dl19", "dl20", "dl21", "dl22", "dl23"]
    ece = {(s, d): v for d in dl for s, v in [("qwen3.5-9b-prompted", 0.3), ("qwen3.5-9b-reranker", 0.1)]}
    count = {(s, d): 7.0 for s, _ in ece for d in dl}
    tex = calibration_table(ece, ece, count, {("qwen3.5-9b-prompted", d): 0.2 for d in dl}, count, 8.6)
    assert "always guessing the median count: 8.6" in tex
    assert "& base model & \\underline{.300}" in tex
    assert "\\textit{Ours} & \\textbf{.100}" in tex
    assert "\\textcolor{black!50}{\\textbf{.100}}" in tex
    assert ";" not in tex.split("\\label")[0]

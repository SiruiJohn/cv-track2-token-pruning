# Paired bootstrap CIs over saved per-sample logs (CPU only).
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A800 = ROOT / "eval_results" / "a800"
E2E = ROOT / "eval_results" / "r1_e2e"
MA = ROOT / "eval_results"
OUT = ROOT / "eval_results" / "bootstrap_ci"
N_BOOT = 10000
BASE_SEED = 1234
OCR_IDENTITY = ("question_type", "dataset", "ground_truth")
SPECS = {
    "ocrbench": (1000, "score", "OCRBench score points (out of 1000)", OCR_IDENTITY),
    "method_a": (300, "score", "OCRBench subset score points (out of 300)", OCR_IDENTITY),
    "chartqa": (2500, "relaxed_overall", "ChartQA percentage points", ("split",)),
    "mme": (2374, "score", "MME official score points", ("category", "question_id", "key")),
    "r1": (1000, "score", "OCRBench score points (out of 1000)", ("question_type",)),
}


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                            delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def load_jsonl(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            idx = row["idx"]
            if type(idx) is not int or idx in rows:
                raise ValueError(f"{path}:{line_no}: invalid or duplicate idx {idx!r}")
            if "qtype" in row:
                row["question_type"] = row["qtype"]
            rows[idx] = row
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def require_coverage(rows, expected, label):
    required = set(range(expected))
    if rows.keys() != required:
        missing = sorted(required - rows.keys())[:5]
        extra = sorted(rows.keys() - required)[:5]
        raise ValueError(f"{label}: expected idx 0..{expected - 1}; missing={missing}, extra={extra}")


def check_identity(a, b, indices, fields, label, required=()):
    """Check identity metadata in every pair and return the fields verified."""
    verified = []
    for field in fields:
        present = (len(a) > 0 and all(field in a[i] and field in b[j] for i, j in indices))
        if not present:
            if field in required:
                raise ValueError(f"{label}: missing identity field {field}")
            # Slim historical logs may omit an entire column. Check any remaining rows.
        for i, j in indices:
            if field in a[i] and field in b[j] and a[i][field] != b[j][field]:
                raise ValueError(f"{label}: mismatched {field} at idx {i}/{j}")
        if present:
            verified.append(field)
    return verified


def binary_scores(rows, key):
    scores = {}
    for idx, row in rows.items():
        value = row[key]
        if value not in (0, 1):
            raise ValueError(f"idx {idx}: expected binary {key}, got {value!r}")
        scores[idx] = int(value)
    return scores


def comparison_seed(name):
    digest = hashlib.sha256(f"{BASE_SEED}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def boot_binary(a, b, seed, n_boot=N_BOOT, scale=1.0):
    """Resample aligned item differences and return the scaled sum and interval."""
    d = np.asarray(a, dtype=np.int64) - np.asarray(b, dtype=np.int64)
    n = len(d)
    rng = np.random.default_rng(seed)
    totals = np.empty(n_boot)
    for start in range(0, n_boot, 256):
        stop = min(start + 256, n_boot)
        pick = rng.integers(0, n, size=(stop - start, n))
        totals[start:stop] = d[pick].sum(axis=1) * scale
    return float(d.sum() * scale), np.percentile(totals, [2.5, 97.5])


def mme_pair_points(correct):
    # eval_bench.t_mme_agg awards 50 points per correct answer plus 100 for both.
    return 50 * correct + 100 * (correct == 2)


def mme_pairs(rows, scores):
    pairs = defaultdict(lambda: defaultdict(list))
    for idx, row in rows.items():
        pairs[row["category"]][row["question_id"]].append(scores[idx])
    by_category = {}
    for category, questions in pairs.items():
        if any(len(pair) != 2 for pair in questions.values()):
            raise ValueError(f"MME category {category}: expected exactly two answers per question_id")
        by_category[category] = {qid: mme_pair_points(sum(pair)) for qid, pair in questions.items()}
    return by_category


def boot_mme(a, b, seed, n_boot=N_BOOT):
    """Resample aligned pairs within category and sum official category means."""
    if a.keys() != b.keys():
        raise ValueError("MME category sets differ")
    rng = np.random.default_rng(seed)
    totals = np.zeros(n_boot)
    total_a = total_b = 0.0
    for category in sorted(a):
        pa, pb = a[category], b[category]
        if pa.keys() != pb.keys():
            raise ValueError(f"MME category {category}: question_id sets differ")
        qids = sorted(pa)
        va = np.array([pa[q] for q in qids])
        vb = np.array([pb[q] for q in qids])
        total_a += round(float(va.mean()), 2)
        total_b += round(float(vb.mean()), 2)
        pick = rng.integers(0, len(qids), size=(n_boot, len(qids)))
        totals += np.round(va[pick].mean(axis=1), 2) - np.round(vb[pick].mean(axis=1), 2)
    return round(total_a, 2), round(total_b, 2), np.percentile(totals, [2.5, 97.5])


def find_run(run):
    for base in (A800, E2E, MA):
        path = base / run / "preds.jsonl"
        if path.is_file():
            return path
    raise FileNotFoundError(run)


def verify_total(path, metric, total, expected_n):
    summary = json.loads(path.with_name("preds_summary.json").read_text(encoding="utf-8"))
    if summary["n"] != expected_n or abs(summary[metric] - total) > 1e-6:
        raise ValueError(f"{path}: recomputed {metric}={total}, n={expected_n} disagrees with summary")


def compare(name, run_a, run_b, benchmark, *, cross_runner=False):
    expected, key, unit, fields = SPECS[benchmark]
    path_a, path_b = find_run(run_a), find_run(run_b)
    a, b = load_jsonl(path_a), load_jsonl(path_b)
    full_b = 1000 if benchmark == "method_a" else expected
    require_coverage(a, expected, path_a)
    require_coverage(b, full_b, path_b)
    scores_a, scores_b = binary_scores(a, key), binary_scores(b, key)
    right = range(expected)
    policy = "shared runner and idx; metadata fields checked below"
    required = fields
    if benchmark == "method_a":
        right = sorted({round(i * full_b / expected) for i in range(expected)})
        if len(right) != expected:
            raise ValueError(f"{name}: unexpected subset mapping length {len(right)}")
        policy = "range(300) mapped to round(i * 1000 / 300) from eval_ocrbench.py"
    elif benchmark == "ocrbench" and any("ground_truth" not in rows[0] for rows in (a, b)):
        required = ("question_type",)
        if all("ground_truth" not in rows[0] for rows in (a, b)):
            policy = "shared eval_bench order and idx; question_type checked; logs have no reference answer"
        else:
            policy = "shared dataset order and idx; historical learned log lacks answer and source fields"
    elif cross_runner:
        policy = "idx and category order checked across runners; identity unconfirmed"
    indices = list(zip(range(expected), right))
    verified = check_identity(a, b, indices, fields, name, required)
    seed = comparison_seed(name)
    resampling_unit = "item"
    n = expected
    if benchmark == "mme":
        pa, pb = mme_pairs(a, scores_a), mme_pairs(b, scores_b)
        score_a, score_b, ci = boot_mme(pa, pb, seed)
        n = sum(len(qs) for qs in pa.values())
        resampling_unit = "question pair stratified by category"
        policy = "idx metadata checked, then (category, question_id) pairs aligned"
        verify_total(path_a, "mme_total", score_a, expected)
        verify_total(path_b, "mme_total", score_b, full_b)
        diff = score_a - score_b
    else:
        scale = 100.0 / expected if benchmark == "chartqa" else 1.0
        av, bv = ([scores_a[i] for i, _ in indices], [scores_b[j] for _, j in indices])
        if benchmark == "chartqa":
            verify_total(path_a, "relaxed_overall_pct", sum(av) * scale, expected)
            verify_total(path_b, "relaxed_overall_pct", sum(bv) * scale, full_b)
        else:
            verify_total(path_a, "final_score_of_1000", sum(scores_a.values()), expected)
            verify_total(path_b, "final_score_of_1000", sum(scores_b.values()), full_b)
        score_a, score_b = sum(av) * scale, sum(bv) * scale
        if cross_runner:
            diff, ci = score_a - score_b, None
        else:
            diff, ci = boot_binary(av, bv, seed, scale=scale)
    row = {
        "comparison": name, "benchmark": benchmark, "a": run_a, "b": run_b,
        "inputs": [{"path": p.relative_to(ROOT).as_posix(), "sha256": file_sha256(p)}
                   for p in (path_a, path_b)],
        "n": n, "unit": unit, "score_a": round(score_a, 2), "score_b": round(score_b, 2),
        "diff": round(diff, 2), "ci95": None if ci is None else [round(float(x), 2) for x in ci],
        "status": "descriptive_only" if ci is None else "paired",
        "alignment": {"rule": policy, "verified_fields": verified},
    }
    if ci is None:
        row["reason"] = "R1 logs lack common item IDs, questions and reference answers; category order alone cannot establish cross-runner identity."
    else:
        row.update(resampling_unit=resampling_unit, seed=str(seed))
    print(f"{name:38s} {row['diff']:+8.2f}  {row['ci95'] or row['status']}")
    return row


def main():
    ocr = "ocrbench"
    runs = [
        (ocr, "ocrbench_vz70_vs_rand70", "a800_vz70_ocrbench", "a800_b2rand70_ocrbench"),
        ("chartqa", "chartqa_vz70_vs_rand70", "a800_chartqa_vz70", "a800_chartqa_b2rand70"),
        ("mme", "mme_vz70_vs_rand70", "a800_mme_vz70", "a800_mme_b2rand70"),
        (ocr, "ocrbench_learned70_vs_vz70", "a800_learned70_ocrbench", "a800_vz70_ocrbench"),
        ("chartqa", "chartqa_learned70_vs_vz70", "a800_chartqa_learned70", "a800_chartqa_vz70"),
        ("mme", "mme_learned70_vs_vz70", "a800_mme_learned70", "a800_mme_vz70"),
        (ocr, "ocrbench_learned70v2_vs_vz70", "a800_learned70v2_ocrbench", "a800_vz70_ocrbench"),
        (ocr, "ocrbench_learned70v2_vs_rand70", "a800_learned70v2_ocrbench", "a800_b2rand70_ocrbench"),
        (ocr, "ocrbench_learned50v2_vs_vz50", "a800_learned50v2_ocrbench", "a800_vz50_ocrbench"),
        (ocr, "ocrbench_vz50_vs_rand50", "a800_vz50_ocrbench", "a800_b2rand50_ocrbench"),
        (ocr, "ocrbench_vz30_vs_rand30", "ablation_budget/ocr_vz30", "ablation_budget/ocr_rand30"),
        (ocr, "ocrbench_vz10_vs_rand10", "ablation_budget/ocr_vz10", "ablation_budget/ocr_rand10"),
        (ocr, "ocrbench_rand50_vs_rand70", "a800_b2rand50_ocrbench", "a800_b2rand70_ocrbench"),
        (ocr, "ocrbench_learned50v2_vs_rand50", "a800_learned50v2_ocrbench", "a800_b2rand50_ocrbench"),
        ("r1", "r1_null50_vs_uniform50(vz50)", "null50_ocrbench", "a800_vz50_ocrbench"),
        ("r1", "r1_r1b25_50_vs_null50", "r1b25_ocrbench", "null50_ocrbench"),
        ("r1", "r1_r1b50_50_vs_null50", "r1b50_ocrbench", "null50_ocrbench"),
        ("r1", "r1_null70_vs_vz70", "null70_ocrbench", "a800_vz70_ocrbench"),
        ("r1", "r1_r1b70_vs_null70", "r1b70_ocrbench", "null70_ocrbench"),
        ("r1", "r1_r1b70_vs_vz70", "r1b70_ocrbench", "a800_vz70_ocrbench"),
        ("method_a", "methodA_a05_vs_attention768", "methodA_a05", "visionzip70_ocrbench"),
        ("method_a", "methodA_a10_vs_attention768", "methodA_a10", "visionzip70_ocrbench"),
        ("method_a", "methodA_a20_vs_attention768", "methodA_a20", "visionzip70_ocrbench"),
        ("method_a", "methodA_purerel_vs_random768", "methodA_rel", "b2random70_ocrbench"),
    ]
    rows = [compare(name, a, b, bench, cross_runner=(bench == "r1" and b.startswith("a800_")))
            for bench, name, a, b in runs]
    summary = {
        "schema_version": 2,
        "protocol": {
            "interval": "paired percentile bootstrap 95%; exploratory, unadjusted for multiplicity",
            "n_resamples": N_BOOT, "numpy_version": np.__version__, "rng": "NumPy PCG64",
            "seed_rule": "first 8 bytes (big-endian) of SHA-256 of UTF-8 '1234:<comparison>'",
            "mme_aggregation": "sum two-decimal category means of 50 * correct + 100 * both_correct",
        },
        "comparisons": rows,
    }
    atomic_write(OUT / "summary.json", json_text(summary))
    print("saved", OUT / "summary.json")


if __name__ == "__main__":
    main()

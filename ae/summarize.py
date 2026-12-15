"""Average the search runs of one dataset and compare them with Table 3.

Usage: python3 ae/summarize.py <dataset> <results_dir> <target_L>
"""
import glob
import os
import sys

# PageANN's row in Table 3 (Recall@10 closest to 0.9, mean of 5 runs, paper machine).
TABLE3 = {
    "sift100m": {"L": 68, "qps": 2799.84, "lat_ms": 5.68, "ios": 54.2, "recall": 89.56},
    "spacev100m": {"L": 50, "qps": 4129.38, "lat_ms": 3.86, "ios": 35.9, "recall": 90.21},
    "deep100m": {"L": 38, "qps": 5326.06, "lat_ms": 2.99, "ios": 30.10, "recall": 90.18},
}


def parse(path):
    """Return {L: (qps, latency_us, mean_ios, recall@10)} from one search log."""
    rows, in_table = {}, False
    with open(path) as f:
        for line in f:
            if "SEARCH PERFORMANCE RESULTS" in line:
                in_table = True
                continue
            if not in_table:
                continue
            parts = line.split()
            if len(parts) >= 12 and parts[0].isdigit():
                # Columns: L B QPS Latency IO CPU Lat-IO MeanIOs Hops Nodes/Hop CacheHit% Recall@10 ...
                rows[int(parts[0])] = (float(parts[2]), float(parts[3]), float(parts[7]), float(parts[11]))
    return rows


def main():
    ds, res_dir, target_l = sys.argv[1], sys.argv[2], int(sys.argv[3])
    runs = [parse(p) for p in sorted(glob.glob(os.path.join(res_dir, "run*.log")))]
    runs = [r for r in runs if r]
    if not runs:
        sys.exit(f"No results found in {res_dir}")

    avg = {}
    for L in sorted(set.intersection(*(set(r) for r in runs))):
        vals = [r[L] for r in runs]
        avg[L] = tuple(sum(v[i] for v in vals) / len(vals) for i in range(4))

    print(f"\n{ds}: mean of {len(runs)} runs")
    print(f"{'L':>5} {'QPS':>9} {'Lat(ms)':>8} {'MeanIOs':>8} {'Recall@10':>10}")
    for L, (qps, lat, ios, rec) in avg.items():
        mark = "  <- Table 3 L" if L == target_l else ""
        print(f"{L:>5} {qps:>9.1f} {lat / 1000:>8.2f} {ios:>8.1f} {rec:>10.2f}{mark}")

    t = TABLE3[ds]
    if target_l not in avg:
        sys.exit(f"L={target_l} missing from the results")
    qps, lat, ios, rec = avg[target_l]
    closest = min(avg, key=lambda L: abs(avg[L][3] - 90.0))

    print(f"\nComparison with Table 3 at L={target_l}")
    print(f"{'Metric':<12} {'Measured':>10} {'Table 3':>10} {'Diff':>8}")
    for name, m, p in (("Mean I/Os", ios, t["ios"]), ("Recall@10", rec, t["recall"]),
                       ("QPS", qps, t["qps"]), ("Latency ms", lat / 1000, t["lat_ms"])):
        print(f"{name:<12} {m:>10.2f} {p:>10.2f} {100 * (m - p) / p:>+7.1f}%")
    ok = abs(ios - t["ios"]) / t["ios"] <= 0.05
    print(f"\nC2 (mean I/Os within 5% of Table 3): {'PASS' if ok else 'CHECK'}")
    print("QPS and latency depend on the CPU and SSD; they are for reference only.")
    print(f"L with Recall@10 closest to 90% in this run: {closest} (Table 3 used L={t['L']})")


if __name__ == "__main__":
    main()

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate Convection case-study runs.")
    parser.add_argument("--root", default="results/convection_case_study")
    parser.add_argument("--outdir", default=None)
    return parser.parse_args()


def load_summaries(root):
    rows = []
    for path in Path(root).rglob("summary.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        config_path = path.parent / "config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            data["tolerance_change"] = config.get("tolerance_change")
            data["tolerance_grad"] = config.get("tolerance_grad")
            data["device_resolved"] = config.get("device_resolved")
            data["n_params"] = config.get("n_params")
        data["summary_path"] = str(path)
        rows.append(data)
    return rows


def write_summary_csv(rows, outdir):
    if not rows:
        return
    keys = sorted({key for row in rows for key in row.keys()})
    path = outdir / "summary.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot_final_error(rows, outdir):
    if not rows:
        return
    labels = []
    values = []
    for row in sorted(rows, key=lambda r: (r["beta"], r["precision"], r["optimizer"], r["seed"])):
        labels.append(f"b{row['beta']} {row['precision']} {row['optimizer']} s{row['seed']}")
        values.append(row["final_relative_l2"])
    plt.figure(figsize=(max(8, len(labels) * 0.35), 4))
    plt.bar(range(len(values)), values)
    plt.yscale("log")
    plt.xticks(range(len(labels)), labels, rotation=70, ha="right", fontsize=8)
    plt.ylabel("final relative L2")
    plt.tight_layout()
    plt.savefig(outdir / "final_error_by_condition.png", dpi=180)
    plt.close()


def plot_alignment_vs_error(rows, outdir):
    rows = [
        row
        for row in rows
        if row.get("final_grad_alignment_intra") is not None
        and not math.isnan(float(row["final_grad_alignment_intra"]))
    ]
    if not rows:
        return
    plt.figure(figsize=(5, 4))
    for row in rows:
        marker = "o" if row["precision"] == "fp32" else "s"
        plt.scatter(
            row["final_grad_alignment_intra"],
            row["final_relative_l2"],
            marker=marker,
            label=f"b{row['beta']} {row['precision']} {row['optimizer']}",
        )
    plt.yscale("log")
    plt.xlabel("final intra-step alignment")
    plt.ylabel("final relative L2")
    handles, labels = plt.gca().get_legend_handles_labels()
    seen = {}
    for handle, label in zip(handles, labels):
        seen.setdefault(label, handle)
    plt.legend(seen.values(), seen.keys(), fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(outdir / "alignment_vs_error.png", dpi=180)
    plt.close()


def plot_tolerance_sweep(rows, outdir):
    rows = [
        row
        for row in rows
        if row.get("optimizer") == "lbfgs"
        and row.get("precision") == "fp32"
        and row.get("tolerance_change") is not None
    ]
    if not rows:
        return
    grouped = {}
    for row in rows:
        key = (row["beta"], row["tolerance_change"])
        grouped.setdefault(key, []).append(row["final_relative_l2"])

    plt.figure(figsize=(5, 4))
    for beta in sorted({key[0] for key in grouped}):
        xs = []
        ys = []
        for (_, tolerance), values in sorted(
            ((key, values) for key, values in grouped.items() if key[0] == beta),
            key=lambda item: float(item[0][1]),
        ):
            xs.append(float(tolerance))
            ys.append(sum(values) / len(values))
        plt.plot(xs, ys, marker="o", label=f"beta={beta}")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("tolerance_change")
    plt.ylabel("mean final relative L2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "tolerance_sweep.png", dpi=180)
    plt.close()


def load_metrics(path):
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_phase_curves(root, outdir):
    metric_paths = list(Path(root).rglob("metrics.csv"))
    if not metric_paths:
        return
    plt.figure(figsize=(5, 4))
    for path in metric_paths:
        rows = load_metrics(path)
        if not rows:
            continue
        label = path.parent.name.replace("convection_", "")
        xs = [float(row["total_loss"]) for row in rows]
        ys = [float(row["relative_l2"]) for row in rows]
        plt.plot(xs, ys, marker="o", markersize=2, linewidth=1, label=label)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("total loss")
    plt.ylabel("relative L2")
    plt.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    plt.savefig(outdir / "loss_error_phase_curves.png", dpi=180)
    plt.close()


def main():
    args = parse_args()
    root = Path(args.root)
    outdir = Path(args.outdir) if args.outdir else root / "analysis"
    outdir.mkdir(parents=True, exist_ok=True)
    rows = load_summaries(root)
    write_summary_csv(rows, outdir)
    plot_final_error(rows, outdir)
    plot_alignment_vs_error(rows, outdir)
    plot_tolerance_sweep(rows, outdir)
    plot_phase_curves(root, outdir)
    print(f"Aggregated {len(rows)} runs into {outdir}")


if __name__ == "__main__":
    main()

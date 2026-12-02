"""Render scaling VRAM/runtime crossover and precision gradient-drift figures."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FIGURES = Path(__file__).resolve().parent / "figures"

METHOD_STYLE = {
    "reversible": {"label": "Reversible Euler (2 states)", "color": "#157367", "marker": "o"},
    "recursive_44": {"label": "Recursive (44 checkpoints)", "color": "#4c78a8", "marker": "s"},
    "recursive_full": {"label": "Recursive full (1,000 checkpoints)", "color": "#a14329", "marker": "^"},
}


def read_csv(path, integers, floats=()):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in integers:
            row[field] = int(row[field])
        for field in floats:
            row[field] = float(row[field]) if row[field] else None
    return rows


def plot_vram_and_runtime(benchmarks, figures_dir):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.84, bottom=0.12, wspace=0.26, hspace=0.34)
    dims = sorted({row["dim"] for row in benchmarks})

    for col, dtype in enumerate(("float32", "float64")):
        ax_vram = axes[0, col]
        ax_time = axes[1, col]
        t1_rows = [r for r in benchmarks if r["dtype"] == dtype and r["save_mode"] == "t1" and r["status"] == "ok"]
        steps_rows = [r for r in benchmarks if r["dtype"] == dtype and r["save_mode"] == "steps" and r["status"] == "ok"]

        for method, style in METHOD_STYLE.items():
            pts = sorted((r for r in t1_rows if r["method"] == method), key=lambda r: r["dim"])
            xs = [r["dim"] for r in pts]
            ax_vram.plot(xs, [r["peak_vram_mib"] for r in pts], label=style["label"], color=style["color"], marker=style["marker"], lw=2)
            ax_time.plot(xs, [r["ms_per_update"] for r in pts], label=style["label"], color=style["color"], marker=style["marker"], lw=2)

        if steps_rows:
            for method in ("reversible", "recursive_44"):
                pts = sorted((r for r in steps_rows if r["method"] == method), key=lambda r: r["dim"])
                style = METHOD_STYLE[method]
                ax_vram.scatter(
                    [r["dim"] for r in pts],
                    [r["peak_vram_mib"] for r in pts],
                    facecolors="none",
                    edgecolors=style["color"],
                    s=85,
                    linewidths=1.8,
                    marker="D",
                    label=f"{style['label'].split(' (')[0]} SaveAt(steps=True)" if col == 1 else None,
                    zorder=5,
                )

        for ax in (ax_vram, ax_time):
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(dims, [str(d) for d in dims])
            ax.grid(alpha=0.25, which="both", lw=0.6)

        ax_vram.set_title(f"{dtype} · Peak JAX GPU VRAM", loc="left", fontweight="bold")
        ax_vram.set_ylabel("Peak allocated VRAM (MiB)")
        ax_time.set_title(f"{dtype} · Step runtime (50 updates)", loc="left", fontweight="bold")
        ax_time.set_xlabel("State dimension D (batch B=256, N=1,000 steps)")
        ax_time.set_ylabel("Runtime per update (ms)")

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01), frameon=False)
    fig.text(0.09, 0.94, "High-dimensional Reversible Neural ODE scaling on NVIDIA L4", fontsize=15, fontweight="bold")
    fig.text(
        0.09, 0.895,
        "State dimension D ∈ {2, 32, 128, 512} | batch B = 256 | 1,000 Euler steps | SaveAt(t1=True) vs SaveAt(steps=True)",
        color="#505560", fontsize=10,
    )
    out = figures_dir / "reversible_scaling_vram_runtime.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Rendered {out}")


def plot_gradient_drift(grad_rows, figures_dir):
    modes = {
        "default_tf32": "Float32 (default TF32)",
        "highest_fp32": "Float32 (IEEE FP32)",
        "float64": "Float64",
    }
    fig, axes = plt.subplots(1, len(modes), figsize=(13.8, 4.9), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.79, bottom=0.20, wspace=0.18)
    dims = sorted({row["dim"] for row in grad_rows})
    horizons = sorted({row["n_steps"] for row in grad_rows})
    dim_colors = {2: "#157367", 32: "#4c78a8", 128: "#e45756", 512: "#543005"}

    for ax, (mode, title) in zip(axes, modes.items(), strict=True):
        sub = [row for row in grad_rows if row["matmul_precision"] == mode and row["rel_grad_l2_err"] is not None]
        for dim in dims:
            pts = sorted((r for r in sub if r["dim"] == dim), key=lambda r: r["n_steps"])
            if not pts:
                continue
            ax.plot(
                [r["n_steps"] for r in pts],
                [max(r["rel_grad_l2_err"], 1e-17) for r in pts],
                marker="o",
                lw=2,
                color=dim_colors.get(dim, "#333333"),
                label=f"D = {dim}",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(horizons, [str(h) for h in horizons])
        ax.set_ylim(1e-17, 1e-3)
        ax.set_xlabel("Integration horizon (steps)")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(alpha=0.25, which="both", lw=0.6)

    axes[0].set_ylabel("Relative L2 gradient error")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(dims), bbox_to_anchor=(0.5, 0.01), frameon=False)
    fig.text(0.08, 0.93, "Reversible Euler gradient error by matmul precision on NVIDIA L4", fontsize=14, fontweight="bold")
    fig.text(
        0.08, 0.865,
        "Reference: direct scan autodiff | Batch 16 | Step size 0.005 | Coupling 0.999",
        color="#505560", fontsize=10,
    )
    out = figures_dir / "reversible_precision_gradient_drift.png"
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Rendered {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES, help="Directory containing both backing CSVs")
    args = parser.parse_args()
    benchmarks = read_csv(args.figures_dir / "reversible_scaling_vram_runtime.csv", ("dim",), ("peak_vram_mib", "ms_per_update"))
    grad_rows = read_csv(args.figures_dir / "reversible_precision_gradient_drift.csv", ("dim", "n_steps"), ("rel_grad_l2_err",))
    plot_vram_and_runtime(benchmarks, args.figures_dir)
    plot_gradient_drift(grad_rows, args.figures_dir)


if __name__ == "__main__":
    main()

"""Paper figures generated directly from aggregate JSON summaries (zero UIDs, zero report text).

Inputs:
  - analysis/shared_error_summary.json
  - analysis/v4_controls_20261125_final.json
  - analysis/teacher_controls_manifest.json

Usage (from the paper folder): py -3.11 figures/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INK, MUTED, GRID, AXIS = "#0b0b0b", "#5f5e58", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, TEAL, PURPLE = "#2a78d6", "#eb6834", "#1b8a6b", "#7a5195"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def fig_shared_errors():
    s = json.loads((ROOT / "analysis/shared_error_summary.json").read_text(encoding="utf-8"))
    per = s["per_target"]
    targets = list(per)[::-1]
    fn = [per[t]["all_wrong_false_negative"] for t in targets]
    fp = [per[t]["all_wrong_false_positive"] for t in targets]
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    y = range(len(targets))
    ax.barh(y, fn, color=BLUE, height=0.62, label="missed positive (all six say negative)")
    ax.barh(
        y,
        fp,
        left=fn,
        color=ORANGE,
        height=0.62,
        edgecolor="white",
        linewidth=1.0,
        label="false positive (all six say positive)",
    )
    for i, t in enumerate(targets):
        ax.text(fn[i] + fp[i] + 0.3, i, f"{fn[i] + fp[i]}/58", va="center", color=INK, fontsize=7)
    ax.set_yticks(list(y), targets)
    ax.set_xlabel("cells wrong for every labeler")
    ax.set_xlim(0, 22)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), frameon=False, fontsize=6.5, ncol=1)
    fig.tight_layout()
    fig.savefig(HERE / "fig_shared_errors.pdf")
    fig.savefig(HERE / "fig_shared_errors.png", dpi=200)
    plt.close(fig)


def fig_teacher_vs_student():
    v4 = json.loads((ROOT / "analysis/v4_controls_20261125_final.json").read_text(encoding="utf-8"))
    man = json.loads((ROOT / "analysis/teacher_controls_manifest.json").read_text(encoding="utf-8"))
    ms = v4["multi_seed_summary"]
    ent = man["non_gold_mean_binary_entropy"]
    corr = v4["teacher_vs_student_corr_s123"]

    teacher_aucs = {
        "base_v1": 0.8918727754877356,
        "base_label_smooth_005": 0.8918727754877356,
        "base_temp_matched": 0.8918727754877356,
        "actual_replace_sol": 0.8892051106061215,
        "base_redundant_4th": 0.891968094901562,
        "qwen_add": 0.890560900250942,
        "combined": 0.888266493450775,
    }
    # (arm_key, display_label, K, is_control, x_jitter_auc, panel_a_offset, panel_b_offset, use_arrow_b)
    spec = [
        ("base_v1", "base", 3, False, 0.0, (-6, -7, "right"), (6, -6, "left"), False),
        ("base_label_smooth_005", "base + LS(0.05)", 3, True, -0.00010, (-5, -3, "right"), (-6, -12, "right"), False),
        ("base_temp_matched", "base + temp", 3, True, 0.00000, (-5, 4, "right"), (12, -13, "left"), True),
        ("actual_replace_sol", "Sol->Harness", 3, False, 0.0, (-5, -14, "right"), (6, 2, "left"), False),
        ("base_redundant_4th", "redundant 4th", 4, True, 0.00010, (6, 2, "left"), (-6, 0, "right"), False),
        ("qwen_add", "+Qwen", 4, False, 0.0, (6, -1, "left"), (8, -3, "left"), False),
        ("combined", "combined", 4, False, 0.0, (5, 16, "left"), (12, 16, "left"), True),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)

    legend_seen = set()
    for key, label, k, is_ctrl, xjit, off_a, off_b, arrow_b in spec:
        per_s = ms[key]["delta_vs_base_per_seed"]
        vals = [per_s["seed1"], per_s["seed2"], per_s["seed3"]]
        mean = ms[key]["delta_vs_base_mean"]
        tauc = teacher_aucs[key] + xjit
        h = ent[key]

        if k == 4 and not is_ctrl:
            color, marker, cat = TEAL, "o", "4-source diverse (+Qwen)"
        elif k == 4 and is_ctrl:
            color, marker, cat = BLUE, "D", "4-source redundant (no Qwen)"
        elif is_ctrl:
            color, marker, cat = PURPLE, "^", "3-source probability control"
        else:
            color, marker, cat = ORANGE, "s", "3-source original"
        lbl = cat if cat not in legend_seen else None
        legend_seen.add(cat)

        for ax, xval, (dx, dy, ha), add_lbl, use_arr in (
            (ax1, tauc, off_a, True, False),
            (ax2, h, off_b, False, arrow_b),
        ):
            ax.plot([xval, xval], [min(vals), max(vals)], color=AXIS, linewidth=1.8, solid_capstyle="round", zorder=1)
            ax.scatter([xval] * len(vals), vals, s=15, marker=marker, facecolor="white", edgecolor=color, linewidth=1.0, zorder=2)
            ax.scatter(
                [xval],
                [mean],
                s=40,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=1.0,
                zorder=3,
                label=lbl if add_lbl else None,
            )
            arr_kw = dict(arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8, shrinkA=0, shrinkB=3)) if use_arr else {}
            ax.annotate(
                label,
                (xval, mean),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=6.2,
                color=INK,
                **arr_kw,
            )

    for ax in (ax1, ax2):
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.005, 0.0285)

    ax1.set_xlim(0.8876, 0.8933)
    ax1.set_xlabel("teacher soft-label macro AUC vs. GT58 (span = 0.0037)")
    ax1.set_ylabel("student delta macro AUC vs. base (GT58 OOF)")
    ax1.set_title("(a) Teacher AUC vs. 3-seed student gain", fontsize=8.2, color=INK, pad=6)
    ax1.text(
        0.03,
        0.96,
        f"n = {corr['n']} arms (3 seeds each)\n"
        f"Spearman rho = {corr['spearman_rho']:.2f} (exact p = {corr['spearman_exact_two_sided_p']:.2f})\n"
        f"Pearson r = {corr['pearson_r']:.2f}; hollow = seeds 1 to 3",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=6.2,
        color=MUTED,
    )

    ax2.set_xlim(0.266, 0.398)
    ax2.set_xlabel("non-GT58 teacher mean binary entropy (nats)")
    ax2.set_title("(b) Target entropy & K=4 vs. 3-seed student gain", fontsize=8.2, color=INK, pad=6)
    ax2.text(
        0.97,
        0.96,
        "4th binary source lowers entropy\n"
        "(0.344 -> 0.293 to 0.306)\n"
        "redundant 4th matches +Qwen",
        transform=ax2.transAxes,
        va="top",
        ha="right",
        fontsize=6.2,
        color=MUTED,
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=False,
        fontsize=6.6,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(HERE / "fig_teacher_vs_student.pdf")
    fig.savefig(HERE / "fig_teacher_vs_student.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fig_shared_errors()
    fig_teacher_vs_student()
    print("ok")

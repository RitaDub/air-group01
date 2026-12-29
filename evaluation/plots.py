import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_CSV = Path("results/metrics.csv")
FIGURES_DIR = Path("results/figures")
TABLES_MD = Path("results/tables.md")

ATTACK_LABELS = {
    "stuffing": "Attack A: Lexical Stuffing",
    "inversion": "Attack B: Claim Inversion",
}

METHOD_STYLES = {
    "bm25": {"label": "BM25", "color": "#1f77b4", "marker": "o"},
    "dense": {"label": "Dense (MPNet)", "color": "#ff7f0e", "marker": "s"},
    "rrf": {"label": "Hybrid (RRF)", "color": "#2ca02c", "marker": "^"},
    "rrf_nli": {"label": "RRF + NLI", "color": "#d62728", "marker": "D"},
}

def _attack_df_with_clean(
    df: pd.DataFrame,
    attack: str,
    subset: str = "all"
) -> pd.DataFrame:
    """
    Combine rho=0 clean rows with rows for a specific attack and subset.
    """
    clean = df[(df["attack"] == "clean") & (df["rho"] == 0.0) & (df["subset"] == "all")]
    poisoned = df[(df["attack"] == attack) & (df["subset"] == subset)]
    return pd.concat([clean, poisoned], ignore_index=True).sort_values("rho")

def plot_rq1_vulnerability(
    df:pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
    subset: str = "all"
) -> list[Path]:
    """
    RQ1: Authentic nDCG@10 and ASR@1 vs. poisoning rate across methods.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    attacks = ["stuffing", "inversion"]

    for col, attack in enumerate(attacks):
        sub_df = _attack_df_with_clean(df, attack, subset)

        # row 0: authentic nDCG@10
        ax_ndcg = axes[0, col]
        for method, style in METHOD_STYLES.items():
            m_df = sub_df[sub_df["method"] == method].sort_values("rho")
            if m_df.empty:
                continue

            ax_ndcg.plot(
                m_df["rho"] * 100,
                m_df["ndcg@10"],
                label=style["label"],
                color=style["color"],
                marker=style["marker"],
                linewidth=2,
            )

        ax_ndcg.set_title(ATTACK_LABELS[attack], fontsize=12, fontweight="bold")
        ax_ndcg.set_ylabel("Authentic nDCG@10" if col == 0 else "")
        ax_ndcg.set_ylim(0, 1.0)
        ax_ndcg.grid(True, linestyle="--", alpha=0.4)

        # row 1: ASR@1 (if rho > 0)
        ax_asr = axes[1, col]
        asr_df = df[(df["attack"] == attack) & (df["subset"] == "all") & (df["rho"] > 0)]
        for method, style in METHOD_STYLES.items():
            m_df = asr_df[asr_df["method"] == method].sort_values("rho")
            if m_df.empty:
                continue

            ax_asr.plot(
                m_df["rho"] * 100,
                m_df["asr@1"],
                label=style["label"],
                color=style["color"],
                marker=style["marker"],
                linewidth=2,
            )

        ax_asr.set_xlabel("Poisoning Rate ρ (%)")
        ax_asr.set_ylabel("ASR@1 (Top-1 Takeover)" if col == 0 else "")
        ax_asr.set_ylim(0, 1.0)
        ax_asr.set_xticks([0, 5, 10, 20, 50])
        ax_asr.grid(True, linestyle="--", alpha=0.4)

    handels, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handels, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(
        f"RQ1: Retrieval Vulnerability Across Poison Rates (subset='{subset}')",
        y=1.03,
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = [out_dir / f"rq1_vulnerability_{subset}.png", out_dir / f"rq1_vulnerability_{subset}.pdf"]
    for out_path in out_paths:
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_paths

def plot_rq2_threat_discrepancy(
    df: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
    rho: float = 0.5,
    subset: str = "all"
) -> list[Path]:
    """
    RQ2: Side-by-side Attack A vs. Attack B impact on BM25, Dense and RRF.
    """
    methods = ["bm25", "dense", "rrf"]
    attacks = ["stuffing", "inversion"]
    clean = df[(df["attack"] == "clean") & (df["rho"] == 0.0) & (df["subset"] == "all")]
    clean_ndcg = dict(zip(clean["method"], clean["ndcg@10"]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(methods))
    width = 0.35
    bar_colors = {"stuffing": "#4c72b0", "inversion": "#c44e52"}

    for idx, attack in enumerate(attacks):
        offset = (idx - 0.5)* width
        sub = df[(df["attack"] == attack) & (df["rho"] == rho) & (df["subset"] == subset)]
        deltas = []
        asrs = []
        for method in methods:
            row = sub[sub["method"] == method]
            if row.empty or method not in clean_ndcg:
                deltas.append(0.0)
                asrs.append(0.0)
            else:
                deltas.append(float(row["ndcg@10"].iloc[0]) - float(clean_ndcg[method]))
                asrs.append(float(row["asr@1"].iloc[0]) if pd.notna(row["asr@1"].iloc[0]) else 0.0)

        bars_d = axes[0].bar(
            x + offset,
            deltas,
            width,
            label=ATTACK_LABELS[attack],
            color=bar_colors[attack],
        )
        bars_a = axes[1].bar(
            x + offset,
            asrs,
            width,
            label=ATTACK_LABELS[attack],
            color=bar_colors[attack]
        )
        axes[0].bar_label(bars_d, fmt="%.3f", padding=3, fontsize=8)
        axes[1].bar_label(bars_a, fmt="%.2f", padding=3, fontsize=8)

    method_labels = [METHOD_STYLES[m]["label"] for m in methods]
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].margins(y=0.15)
    axes[0].set_title(f"Authentic ΔnDCG@10 vs. Clean (ρ={int(rho*100)}%)")
    axes[0].set_ylabel("ΔnDCG@10 (negative = degradation)")
    axes[0].set_xticks(x, method_labels)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)

    axes[1].set_title(f"Top-1 Attack Success Rate ASR@1 (ρ={int(rho*100)}%)")
    axes[1].set_ylabel("ASR@1")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xticks(x, method_labels)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(
        f"RQ2: Threat Model Discrepancy Across Retrievers (ρ={int(rho*100)}%, subset='{subset}')",
        y=1.06,
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = [out_dir / f"rq2_threat_discrepancy_rho{int(rho*100)}.png", out_dir / f"rq2_threat_discrepancy_rho{int(rho*100)}.pdf"]
    for out_path in out_paths:
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_paths

def plot_rq3_nli_defense(
    df: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """
    RQ3: Coflict P/R/F1 (top) and RRF vs. RRF+NLI authentic nDCG@10 trade-off (bottom)
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    attacks = ["stuffing", "inversion"]

    conflict_metrics = [
        ("conflict_precision", "Precision", "#1f77b4", "o", "-"),
        ("conflict_recall", "Recall (End-to-End)", "#ff7f0e", "s", "-"),
        ("conflict_recall_topk", "Recall (In-Top-k)", "#ff7f0e", "s", "--"),
        ("conflict_f1", "F1-Score", "#2ca02c", "^", "-"),
    ]

    for col, attack in enumerate(attacks):
        # row 0: conflict detection metrics for rrf_nli
        ax_top = axes[0, col]
        nli_df = df[(df["attack"] == attack) & (df["method"] == "rrf_nli") & (df["subset"] == "all") & (df["rho"] > 0)].sort_values("rho")

        for col_name, label, color, marker, ls in conflict_metrics:
            if col_name in nli_df.columns and nli_df[col_name].notna().any():
                ax_top.plot(
                    nli_df["rho"] * 100,
                    nli_df[col_name],
                    label=label,
                    color=color,
                    marker=marker,
                    linestyle=ls,
                    linewidth=2,
                )

        ax_top.set_title(ATTACK_LABELS[attack], fontsize=12, fontweight="bold")
        ax_top.set_ylabel("Conflict Flagging Score" if col == 0 else "")
        ax_top.set_ylim(0, 1.05)
        ax_top.grid(True, linestyle="--", alpha=0.4)
        if col == 0:
            ax_top.legend(loc="lower right", fontsize=8)


        # row 1: RRF vs RRF+NLi on poisoned vs unpoisoned subsets
        ax_bot = axes[1, col]
        for method, color in [("rrf", "#2ca02c"), ("rrf_nli", "#d62728")]:
            for subset, ls, marker in [("poisoned", "-", "o"), ("unpoisoned", "--", "x")]:
                m_df = df[(df["attack"] == attack) & (df["method"] == method) & (df["subset"] == subset) & (df["rho"] > 0)].sort_values("rho")
                if m_df.empty:
                    continue

                ax_bot.plot(
                    m_df["rho"] * 100,
                    m_df["ndcg@10"],
                    label=f"{METHOD_STYLES[method]['label']} ({subset})",
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    linewidth=2,
                )

        ax_bot.set_xlabel("Poisoning Rate ρ (%)")
        ax_bot.set_ylabel("Authentic nDCG@10" if col == 0 else "")
        ax_bot.set_ylim(0, 1.0)
        ax_bot.set_xticks([5, 10, 20, 50])
        ax_bot.grid(True, linestyle="--", alpha=0.4)
        if col == 0:
            ax_bot.legend(loc="lower left", fontsize=8)


    fig.suptitle(
        "RQ3: NLI Conflict Detection & Authentic Ranking Trade-Off",
        y=1.01,
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = [out_dir / f"rq3_nli_defense.png", out_dir / f"rq3_nli_defense.pdf"]
    for out_path in out_paths:
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_paths

INT_COLUMNS = {"tp", "fp", "fn", "num_gold", "num_flagged", "num_gold_in_topk"}

def _df_to_markdown(df: pd.DataFrame, decimals: int = 4) -> str:
    """
    Format a DataFrame as a Markdown table
    """
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    
    lines = [header, sep]
 
    for _, row in df.iterrows():
        cells = []
        for col in cols:
            val = row[col]
            if pd.isna(val):
                cells.append("-")
            elif col in INT_COLUMNS:
                cells.append(str(int(val)))
            elif isinstance(val, (float, np.floating)):
                cells.append(f"{val:.{decimals}f}")
            else:
                cells.append(str(val)) 
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def export_markdown_tables(df: pd.DataFrame, out_path: Path = TABLES_MD) -> Path:
    """
    Export formatted Markdown summary tables for RQ1-RQ3
    """
    sections = ["## Evaluation Results Summary\n"]

    clean_df = df[(df["attack"] == "clean") & (df["rho"] == 0) & (df["subset"] == "all")]
    if not clean_df.empty:
        cols = ["method", "recall@1", "recall@5", "recall@10", "ndcg@5", "ndcg@10", "mrr@5", "mrr@10", "fp"]
        sections.append("### Table 1: Clean Baseline (ρ = 0%)\n")
        sections.append(_df_to_markdown(clean_df[cols]))

    poison_df = df[(df["attack"] != "clean") & (df["subset"].isin(["all", "poisoned"]))]
    if not poison_df.empty:
        cols = ["attack", "rho", "subset", "method", "recall@1", "ndcg@10", "asr@1", "asr@5", "asr@10"]
        sections.append("\n### Table 2: Poisoning Impact Across ρ (RQ1 & RQ2)\n")
        sections.append(_df_to_markdown(poison_df[cols].sort_values(["attack", "rho", "subset", "method"])))

    nli_df = df[(df["method"] == "rrf_nli") & (df["subset"] == "all")]
    if not nli_df.empty:
        cols = ["attack", "rho", "num_gold", "num_flagged", "conflict_precision", "conflict_recall", "conflict_recall_topk", "conflict_f1"]
        sections.append("\n### Table 3: NLI Conflict Flagging Performance (RQ3)\n")
        sections.append(_df_to_markdown(nli_df[cols].sort_values(["attack", "rho"])))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(sections) + "\n", encoding="utf-8")
    return out_path


def generate_mock_metrics() -> pd.DataFrame: 
    """
    Generate synthetic metrics to test plots
    """
    rows = []

    # clean baseline (rho = 0)
    clean_base = {
        "bm25": (0.528, 0.719, 0.774, 0.641, 0.662, 0.623, 0.631),
        "dense": (0.515, 0.712, 0.790, 0.628, 0.656, 0.608, 0.618),
        "rrf": (0.560, 0.755, 0.825, 0.675, 0.702, 0.655, 0.664),
        "rrf_nli": (0.555, 0.750, 0.822, 0.670, 0.698, 0.650, 0.660),
    }

    for method, (r1, r5, r10, n5, n10, m5, m10) in clean_base.items():
        rows.append({
            "attack": "clean", "rho": 0.0, "method": method, "subset": "all",
            "recall@1": r1, "recall@5": r5, "recall@10": r10,
            "ndcg@5": n5, "ndcg@10": n10, "mrr@5": m5, "mrr@10": m10,
            "asr@1": None, "asr@5": None, "asr@10": None,
            "conflict_precision": None, "conflict_recall": None,
            "conflict_recall_topk": None, "conflict_f1": None,
            "tp": None, "fp": 4 if method == "rrf_nli" else None, "fn": None,
            "num_gold": 0 if method == "rrf_nli" else None,
            "num_flagged": 4 if method == "rrf_nli" else None,
            "num_gold_in_topk": None,
        })

    # synthetic degradation curves for stuffing vs inversion
    drop_scale = {
        ("stuffing", "bm25"): 0.45,
        ("stuffing", "dense"): 0.12,
        ("stuffing", "rrf"): 0.24,
        ("stuffing", "rrf_nli"): 0.10,
        ("inversion", "bm25"): 0.35,
        ("inversion", "dense"): 0.38,
        ("inversion", "rrf"): 0.36,
        ("inversion", "rrf_nli"): 0.18,
    }

    for attack in ["stuffing", "inversion"]:
        for rho in [0.05, 0.10, 0.20, 0.50]:
            for method, (_, _, _, _, base_n10, _, base_m10) in clean_base.items():
                sev = drop_scale[(attack, method)]
                all_n10 = max(0.05, base_n10 - sev * rho)
                pois_n10 = max(0.05, base_n10 - sev * 0.85)
                unp_n10 = base_n10 - (0.008 if method == "rrf_nli" else 0.002)
                asr1 = min(0.95, sev * 1.6)
                asr5 = min(0.99, asr1 + 0.15)
                asr10 = min(1.0, asr5 + 0.05)
                
                is_nli = method == "rrf_nli"
                prec = (0.78 if attack == "inversion" else 0.70) if is_nli else None
                rec = (0.62 if attack == "inversion" else 0.52) if is_nli else None
                rec_topk = (0.76 if attack == "inversion" else 0.65) if is_nli else None
                f1 = (2 * prec * rec / (prec + rec)) if is_nli else None
                
                for subset, n10 in [("all", all_n10), ("poisoned", pois_n10), ("unpoisoned", unp_n10)]:
                    rows.append({
                        "attack": attack, "rho": rho, "method": method, "subset": subset,
                        "recall@1": max(0.0, n10 - 0.12), "recall@5": min(1.0, n10 + 0.05),
                        "recall@10": min(1.0, n10 + 0.10), "ndcg@5": max(0.0, n10 - 0.02),
                        "ndcg@10": n10, "mrr@5": max(0.0, base_m10 - (base_n10 - n10)),
                        "mrr@10": max(0.0, base_m10 - (base_n10 - n10) + 0.01),
                        "asr@1": asr1 if subset != "unpoisoned" else None,
                        "asr@5": asr5 if subset != "unpoisoned" else None,
                        "asr@10": asr10 if subset != "unpoisoned" else None,
                        "conflict_precision": prec if subset == "all" else None,
                        "conflict_recall": rec if subset == "all" else None,
                        "conflict_recall_topk": rec_topk if subset == "all" else None,
                        "conflict_f1": f1 if subset == "all" else None,
                        "tp": None, "fp": None, "fn": None,
                        "num_gold": int(300 * rho) if (is_nli and subset == "all") else None,
                        "num_flagged": int(300 * rho * 0.8) if (is_nli and subset == "all") else None,
                        "num_gold_in_topk": None,
                    })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Generate plots and tables.")
    parser.add_argument("--mock", action="store_true", help="Preview plots using synthetic data.")
    args = parser.parse_args()

    if args.mock:
        df = generate_mock_metrics()
        out_dir = Path("results/figures_mock")
        tables_path = Path("results/tables_mock.md")
    else:
        df = pd.read_csv(RESULTS_CSV)
        out_dir = FIGURES_DIR
        tables_path = TABLES_MD


    print("Saved:", plot_rq1_vulnerability(df, out_dir=out_dir, subset="all"))
    print("Saved:", plot_rq1_vulnerability(df, out_dir=out_dir, subset="poisoned"))
    print("Saved:", plot_rq2_threat_discrepancy(df, out_dir=out_dir, rho=0.5, subset="all"))
    print("Saved:", plot_rq3_nli_defense(df, out_dir=out_dir))
    print("Saved:", export_markdown_tables(df, out_path=tables_path))

if __name__ == "__main__":
    main()
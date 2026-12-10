"""
Mario RL Agent — Section 7 Evaluation Figure Suite (v2 Logs, Levels 1-7)
========================================================================
Parses all training logs from outputs_v2/train_*.log and aggregated metrics
from evaluation/paper_evaluation_tables.json across Levels 1-7 (strictly
excluding Level 8) and produces:

1. fig1_reward_trajectories.{pdf,png}:
   3x2 cross-architecture reward return grid (Sparse, Balanced, Dense x
   Curriculum, Separate) across Levels 1-7 (normalized stage width with
   exact episode budgets annotated).
2. fig2_balanced_overview.{pdf,png}:
   2x1 Balanced reward overview comparing Tabular Q-Learning vs. Hybrid
   Expected SARSA rolling win rate (Win50) and epsilon schedule across Levels 1-7.
3. fig3_spotlight_l3_l4_l6.{pdf,png}:
   2x3 spotlight grid focusing on Levels 3 (10k), 4 (20k), and 6 (100k)
   under Balanced reward for Curriculum and Separate training.
4. fig4_sample_efficiency.{pdf,png}:
   2x1 Balanced sample efficiency and generalization bar chart across Levels 1-7:
   Steps to Clear (converging k/8 seeds) vs. 100-Seed Blind Eval Avg Progress (%).

Synchronizes the 4 PDFs to springer_lncs/figures/ and leaves
evaluation/paper_evaluation_tables.{json,md} untouched.
"""

import argparse
import glob
import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DIR = PROJECT_ROOT / "outputs_v2"
DEFAULT_EVAL_DIR = PROJECT_ROOT / "evaluation"
DEFAULT_TABLES_JSON = DEFAULT_EVAL_DIR / "paper_evaluation_tables.json"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "font.size": 10.5,
    "axes.labelsize": 11.0,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "legend.fontsize": 9.0,
    "legend.framealpha": 0.92,
    "figure.titlesize": 13.5,
    "figure.titleweight": "bold",
})

ARCH_COLORS = {
    "tabular": "#1f77b4",
    "hybrid_expected": "#ff7f0e",
}

ARCH_LABELS = {
    "tabular": "Tabular Q-Learning",
    "hybrid_expected": "Hybrid Expected SARSA",
}

STRATEGY_LABELS = {
    "balanced": "Balanced",
    "dense": "Dense",
    "sparse": "Sparse",
}

LEVEL_IDS = [1, 2, 3, 4, 5, 6, 7]
LEVEL_BUDGET_LABELS = {
    1: "L1 (1k)",
    2: "L2 (8k)",
    3: "L3 (10k)",
    4: "L4 (20k)",
    5: "L5 (100k)",
    6: "L6 (100k)",
    7: "L7 (100k)",
}
PAPER_FIG_STEMS = (
    "fig1_reward_trajectories",
    "fig2_balanced_overview",
    "fig3_spotlight_l3_l4_l6",
    "fig4_sample_efficiency",
)


def _format_compact_number(val: float, _pos: Optional[int] = None) -> str:
    abs_v = abs(val)
    if abs_v >= 1_000_000:
        scaled = val / 1_000_000.0
        return f"{scaled:.1f}M" if abs(scaled - round(scaled)) > 1e-6 else f"{int(round(scaled))}M"
    if abs_v >= 1_000:
        scaled = val / 1_000.0
        return f"{scaled:.1f}k" if abs(scaled - round(scaled)) > 1e-6 else f"{int(round(scaled))}k"
    return f"{int(round(val))}"


def _save_figure(fig: plt.Figure, save_pdf: Path, save_png: Path, label: str) -> None:
    save_pdf.parent.mkdir(parents=True, exist_ok=True)
    save_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(save_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Saved {label}: {save_pdf.name} & {save_png.name}")


def load_v2_trajectories(
    log_dir: Path,
) -> Dict[Tuple[str, str, str, int, int], Dict[str, np.ndarray]]:
    """
    Parse logged periodic checkpoints from outputs_v2/train_*.log.
    Key: (arch, mode, reward, level_id, seed)
    Value: dict of numpy arrays: ep, total_ep, win50, reward, eps, states
    """
    fn_re = re.compile(
        r"^train_lvl(?P<lvl>\d+)_(?P<agent>tabular|hybrid)_(?P<mode>curriculum|separate)_(?P<reward>balanced|dense|sparse)_seed(?P<seed>\d+)\.log$"
    )
    line_re = re.compile(
        r"Lvl\s+(?P<lvl>\d+)\s+\(\s*(?P<ep>\d+)/(?P<tot>\d+)\)\s+\|\s+"
        r"Win50:\s*(?P<win>\d+(?:\.\d+)?)%\s+\|\s+"
        r"R:\s*(?P<rew>[+-]?\d+(?:\.\d+)?)\s+\|\s+"
        r"eps:\s*(?P<eps>\d+(?:\.\d+)?)\s+\|\s+"
        r"States:\s*(?P<st>\d+)/"
    )

    store: Dict[Tuple[str, str, str, int, int], Dict[str, np.ndarray]] = {}
    for fpath_str in sorted(glob.glob(str(log_dir / "train_lvl*.log"))):
        fpath = Path(fpath_str)
        m_fn = fn_re.match(fpath.name)
        if not m_fn:
            continue
        lvl = int(m_fn.group("lvl"))
        if lvl not in LEVEL_IDS:
            continue
        arch = "hybrid_expected" if m_fn.group("agent") == "hybrid" else "tabular"
        mode = m_fn.group("mode")
        reward = m_fn.group("reward")
        seed = int(m_fn.group("seed"))

        content = fpath.read_text(encoding="utf-8", errors="ignore")
        matches = line_re.findall(content)
        if not matches:
            continue

        eps_idx, tot_eps, wins, rews, epsilons, states = [], [], [], [], [], []
        for m_lvl, ep_s, tot_s, w_s, r_s, e_s, st_s in matches:
            if int(m_lvl) != lvl:
                continue
            eps_idx.append(float(ep_s))
            tot_eps.append(float(tot_s))
            wins.append(float(w_s))
            rews.append(float(r_s))
            epsilons.append(float(e_s))
            states.append(float(st_s))

        if not eps_idx:
            continue

        store[(arch, mode, reward, lvl, seed)] = {
            "ep": np.array(eps_idx, dtype=float),
            "total_ep": float(tot_eps[0]),
            "win50": np.array(wins, dtype=float),
            "reward": np.array(rews, dtype=float),
            "eps": np.array(epsilons, dtype=float),
            "states": np.array(states, dtype=float),
        }

    return store


def _moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(arr) <= 2:
        return arr
    out = np.empty_like(arr, dtype=float)
    half = window // 2
    for i in range(len(arr)):
        lo = max(0, i - half)
        hi = min(len(arr), i + half + 1)
        out[i] = float(np.mean(arr[lo:hi]))
    return out


def _aggregate_stage_normalized(
    store: Dict[Tuple[str, str, str, int, int], Dict[str, np.ndarray]],
    arch: str,
    mode: str,
    reward: str,
    lvl: int,
    n_grid: int = 40,
    smooth_win: int = 5,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]:
    """
    Interpolate all available seeds for (arch, mode, reward, lvl) onto a normalized
    progress grid u in [0, 1] (only up to each seed's logged max fraction so
    partial runs do not extrapolate). Returns:
    (u_grid, rew_mean, rew_std, win_mean, win_std, eps_mean, n_seeds)
    """
    runs = [
        v for (a, m, r, l, _s), v in store.items()
        if a == arch and m == mode and r == reward and l == lvl
    ]
    if not runs:
        return None

    u_grid = np.linspace(0.0, 1.0, n_grid)
    rew_mat = np.full((len(runs), n_grid), np.nan, dtype=float)
    win_mat = np.full((len(runs), n_grid), np.nan, dtype=float)
    eps_mat = np.full((len(runs), n_grid), np.nan, dtype=float)

    for idx, run in enumerate(runs):
        tot = max(1.0, run["total_ep"])
        frac = run["ep"] / tot
        # Smooth noisy 100-ep reward snapshots slightly on long runs
        w_eff = min(smooth_win, max(1, len(frac) // 5))
        rew_s = _moving_average(run["reward"], w_eff)
        win_s = _moving_average(run["win50"], min(3, max(1, len(frac) // 6)))
        valid = u_grid <= (float(frac[-1]) + 1e-6)
        if np.any(valid):
            rew_mat[idx, valid] = np.interp(u_grid[valid], frac, rew_s)
            win_mat[idx, valid] = np.interp(u_grid[valid], frac, win_s)
            eps_mat[idx, valid] = np.interp(u_grid[valid], frac, run["eps"])

    # Keep grid points with at least 1 valid seed
    counts = np.sum(~np.isnan(rew_mat), axis=0)
    keep = counts >= 1
    if not np.any(keep):
        return None

    u_out = u_grid[keep]
    rew_m = np.nanmean(rew_mat[:, keep], axis=0)
    win_m = np.nanmean(win_mat[:, keep], axis=0)
    eps_m = np.nanmean(eps_mat[:, keep], axis=0)

    rew_sd = np.zeros_like(rew_m)
    win_sd = np.zeros_like(win_m)
    for j, col_idx in enumerate(np.where(keep)[0]):
        col_r = rew_mat[:, col_idx]
        col_r = col_r[~np.isnan(col_r)]
        if len(col_r) > 1:
            rew_sd[j] = float(np.std(col_r, ddof=1))
        col_w = win_mat[:, col_idx]
        col_w = col_w[~np.isnan(col_w)]
        if len(col_w) > 1:
            win_sd[j] = float(np.std(col_w, ddof=1))

    return u_out, rew_m, rew_sd, win_m, win_sd, eps_m, len(runs)


def _draw_normalized_stage_axes(
    ax: plt.Axes,
    show_top_labels: bool = True,
    show_bottom_ticks: bool = True,
) -> None:
    ax.set_xlim(0.0, float(len(LEVEL_IDS)))
    for k in range(1, len(LEVEL_IDS)):
        ax.axvline(float(k), color="#777777", linestyle="--", linewidth=1.0, alpha=0.75)

    centers = [i + 0.5 for i in range(len(LEVEL_IDS))]
    ax.set_xticks(range(len(LEVEL_IDS) + 1))
    ax.set_xticklabels([])
    if show_bottom_ticks:
        ax.set_xticks(centers)
        ax.set_xticklabels([LEVEL_BUDGET_LABELS[l] for l in LEVEL_IDS], fontsize=9.5, fontweight="bold")
        ax.tick_params(axis="x", length=0)

    if show_top_labels:
        y_min, y_max = ax.get_ylim()
        y_span = y_max - y_min if y_max > y_min else 1.0
        for idx, lvl in enumerate(LEVEL_IDS):
            ax.text(
                idx + 0.5,
                y_max + 0.025 * y_span,
                LEVEL_BUDGET_LABELS[lvl],
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
                color="#333333",
            )


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1: Cross-Architecture Reward Trajectories (Levels 1-7)
# ─────────────────────────────────────────────────────────────────────────────
def plot_fig1_reward_trajectories(
    store: Dict[Tuple[str, str, str, int, int], Dict[str, np.ndarray]],
    save_pdf: Path,
    save_png: Path,
) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 9.8), sharex=True)
    strategies = ["sparse", "balanced", "dense"]
    modes = [("curriculum", "Curriculum Transfer"), ("separate", "Separate Training")]

    for r, strat in enumerate(strategies):
        row_mins: List[float] = []
        row_maxs: List[float] = []

        for c, (mode, _mode_title) in enumerate(modes):
            ax = axes[r, c]
            for arch in ("tabular", "hybrid_expected"):
                color = ARCH_COLORS[arch]
                legend_added = False
                for idx, lvl in enumerate(LEVEL_IDS):
                    agg = _aggregate_stage_normalized(store, arch, mode, strat, lvl, n_grid=45, smooth_win=5)
                    if agg is None:
                        continue
                    u, rew_m, rew_sd, _, _, _, n_seeds = agg
                    x = idx + u
                    lbl = ARCH_LABELS[arch] if not legend_added else None
                    legend_added = True
                    ax.plot(x, rew_m, color=color, linewidth=1.7, label=lbl)
                    if n_seeds > 1:
                        ax.fill_between(x, rew_m - rew_sd, rew_m + rew_sd, color=color, alpha=0.18)
                    row_mins.append(float(np.min(rew_m - rew_sd)))
                    row_maxs.append(float(np.max(rew_m + rew_sd)))

        y_lo = min(row_mins) if row_mins else -100.0
        y_hi = max(max(row_maxs), 1.0) if row_maxs else 100.0
        pad = 0.08 * (y_hi - y_lo if y_hi > y_lo else 1.0)
        y_min, y_max = y_lo - pad, y_hi + pad

        for c in range(2):
            ax = axes[r, c]
            ax.set_ylim(y_min, y_max)
            _draw_normalized_stage_axes(
                ax,
                show_top_labels=(r == 0),
                show_bottom_ticks=(r == 2),
            )
            if c == 0:
                ax.set_ylabel(f"{STRATEGY_LABELS[strat]} Return\n(Smoothed Mean)", fontweight="bold")
                ax.legend(loc="upper right", framealpha=0.92)

    for c, (_mode, mode_title) in enumerate(modes):
        axes[0, c].set_title(mode_title, pad=22, fontweight="bold")
        axes[2, c].set_xlabel("Curriculum Stage & Episode Budget (Levels 1–7)", fontweight="bold")

    fig.suptitle(
        "Cross-Architecture Reward Trajectories Across Levels 1–7 (Mean ± 1 SD)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    plt.subplots_adjust(top=0.90, bottom=0.07, left=0.08, right=0.98, hspace=0.18, wspace=0.14)
    _save_figure(fig, save_pdf, save_png, "Fig. 1 (Reward Trajectories L1-L7)")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2: Balanced Overview Win Rate Curves (Levels 1-7)
# ─────────────────────────────────────────────────────────────────────────────
def plot_fig2_balanced_overview(
    store: Dict[Tuple[str, str, str, int, int], Dict[str, np.ndarray]],
    save_pdf: Path,
    save_png: Path,
) -> None:
    fig, (ax_c, ax_s) = plt.subplots(2, 1, figsize=(13.5, 8.0), sharex=True, sharey=True)

    for mode, ax, panel_title in [
        ("curriculum", ax_c, "Curriculum Transfer (Levels 1–7)"),
        ("separate", ax_s, "Separate Training (Fresh Agent Per Stage, Levels 1–7)"),
    ]:
        ax_twin = ax.twinx()
        eps_legend_added = False

        for arch in ("tabular", "hybrid_expected"):
            color = ARCH_COLORS[arch]
            legend_added = False
            for idx, lvl in enumerate(LEVEL_IDS):
                agg = _aggregate_stage_normalized(store, arch, mode, "balanced", lvl, n_grid=45, smooth_win=3)
                if agg is None:
                    continue
                u, _, _, win_m, win_sd, eps_m, n_seeds = agg
                x = idx + u
                lbl = f"{ARCH_LABELS[arch]} (N={n_seeds})" if not legend_added else None
                legend_added = True
                ax.plot(x, win_m, color=color, linewidth=1.8, label=lbl)
                if n_seeds > 1:
                    ax.fill_between(
                        x,
                        np.clip(win_m - win_sd, 0.0, 100.0),
                        np.clip(win_m + win_sd, 0.0, 100.0),
                        color=color,
                        alpha=0.18,
                    )
                if arch == "tabular":
                    eps_lbl = r"Exploration $\epsilon$" if not eps_legend_added else None
                    eps_legend_added = True
                    ax_twin.plot(
                        x,
                        eps_m,
                        color="#666666",
                        linestyle="-." if mode == "curriculum" else ":",
                        linewidth=1.15,
                        alpha=0.75,
                        label=eps_lbl,
                    )

        ax.axhline(80.0, color="#444444", linestyle=":", linewidth=1.1, alpha=0.85, label="80% Reference")
        ax.set_ylim(-3.0, 105.0)
        _draw_normalized_stage_axes(ax, show_top_labels=True, show_bottom_ticks=(mode == "separate"))
        ax.set_ylabel("Training Rolling Win50 (%)", fontweight="bold")
        ax.set_title(panel_title, pad=22, fontweight="bold")

        ax_twin.set_ylim(-0.02, 1.08)
        ax_twin.set_ylabel(r"Exploration Rate ($\epsilon$)", color="#555555", fontweight="bold")
        ax_twin.tick_params(axis="y", labelcolor="#555555")

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_twin.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", framealpha=0.92)

    ax_s.set_xlabel("Curriculum Stage & Episode Budget (Levels 1–7, Balanced Reward)", fontweight="bold")
    fig.suptitle(
        "Balanced Reward Learning Curves Across Levels 1–7 (Tabular Q vs. Hybrid Expected SARSA)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.subplots_adjust(top=0.90, bottom=0.08, left=0.08, right=0.92, hspace=0.28)
    _save_figure(fig, save_pdf, save_png, "Fig. 2 (Balanced Overview L1-L7)")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3: Spotlight Grid for Levels 3, 4, and 6 (Balanced)
# ─────────────────────────────────────────────────────────────────────────────
def plot_fig3_spotlight_l3_l4_l6(
    store: Dict[Tuple[str, str, str, int, int], Dict[str, np.ndarray]],
    save_pdf: Path,
    save_png: Path,
) -> None:
    spotlight_levels = [
        (3, "Level 3 (10k Episodes)"),
        (4, "Level 4 (20k Episodes)"),
        (6, "Level 6 (100k Episodes)"),
    ]
    modes = [("curriculum", "Curriculum Transfer"), ("separate", "Separate Training")]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.8), sharex="col", sharey=True)

    for r, (mode, mode_label) in enumerate(modes):
        for c, (lvl, lvl_title) in enumerate(spotlight_levels):
            ax = axes[r, c]
            ax_twin = ax.twinx()
            eps_plotted = False
            max_ep = 1000.0

            for arch in ("tabular", "hybrid_expected"):
                runs = [
                    v for (a, m, rew, l, _s), v in store.items()
                    if a == arch and m == mode and rew == "balanced" and l == lvl
                ]
                if not runs:
                    continue
                max_ep = max(max_ep, float(runs[0]["total_ep"]))
                ep_grid = runs[0]["ep"]
                win_mat = []
                eps_mat = []
                for run in runs:
                    win_mat.append(np.interp(ep_grid, run["ep"], run["win50"]))
                    eps_mat.append(np.interp(ep_grid, run["ep"], run["eps"]))

                win_arr = np.vstack(win_mat)
                win_m = np.mean(win_arr, axis=0)
                win_sd = np.std(win_arr, axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(win_m)
                eps_m = np.mean(np.vstack(eps_mat), axis=0)

                color = ARCH_COLORS[arch]
                ax.plot(ep_grid, win_m, color=color, linewidth=1.8, label=f"{ARCH_LABELS[arch]} (N={len(runs)})")
                if len(runs) > 1:
                    ax.fill_between(
                        ep_grid,
                        np.clip(win_m - win_sd, 0.0, 100.0),
                        np.clip(win_m + win_sd, 0.0, 100.0),
                        color=color,
                        alpha=0.18,
                    )
                if not eps_plotted:
                    ax_twin.plot(
                        ep_grid,
                        eps_m,
                        color="#666666",
                        linestyle="-." if mode == "curriculum" else ":",
                        linewidth=1.1,
                        alpha=0.72,
                        label=r"$\epsilon$",
                    )
                    eps_plotted = True

            ax.axhline(80.0, color="#444444", linestyle=":", linewidth=1.0, alpha=0.8)
            ax.set_ylim(-3.0, 105.0)
            ax.set_xlim(0.0, max_ep)
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(_format_compact_number))

            ax_twin.set_ylim(-0.02, 1.08)
            if c == 2:
                ax_twin.set_ylabel(r"Exploration ($\epsilon$)", color="#555555", fontweight="bold")
                ax_twin.tick_params(axis="y", labelcolor="#555555")
            else:
                ax_twin.set_yticklabels([])
                ax_twin.tick_params(axis="y", length=0)

            if r == 0:
                ax.set_title(lvl_title, pad=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{mode_label}\nTraining Win50 (%)", fontweight="bold")
            if r == 1:
                ax.set_xlabel("Within-Level Episode", fontweight="bold")
            if r == 0 and c == 0:
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = ax_twin.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, loc="upper right", framealpha=0.92, fontsize=8.5)

    fig.suptitle(
        "Stage Spotlight: Training Win50 (%) on Levels 3, 4, and 6 (Balanced Reward)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.subplots_adjust(top=0.89, bottom=0.09, left=0.07, right=0.94, hspace=0.18, wspace=0.12)
    _save_figure(fig, save_pdf, save_png, "Fig. 3 (Spotlight L3, L4, L6)")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4: Balanced Sample Efficiency & Blind Progress (Levels 1-7)
# ─────────────────────────────────────────────────────────────────────────────
def plot_fig4_sample_efficiency(
    tables_json: Path,
    save_pdf: Path,
    save_png: Path,
) -> None:
    data = json.loads(tables_json.read_text(encoding="utf-8"))
    cfgs = data["configurations"]

    fig, (ax_steps, ax_prog) = plt.subplots(2, 1, figsize=(14.5, 8.6), sharex=True)

    combos = [
        ("tabular", "curriculum", False, "Tabular Curriculum"),
        ("tabular", "separate", True, "Tabular Separate"),
        ("hybrid_expected", "curriculum", False, "Hybrid Expected Curriculum"),
        ("hybrid_expected", "separate", True, "Hybrid Expected Separate"),
    ]
    bar_width = 0.19
    offsets = [-0.285, -0.095, 0.095, 0.285]
    x_indices = np.arange(len(LEVEL_IDS))

    pending_annotations: List[Tuple[plt.Axes, object, float, str]] = []

    for idx, (arch, mode, is_hatched, legend_label) in enumerate(combos):
        color = ARCH_COLORS[arch]
        hatch = "//" if is_hatched else None
        edgecolor = "#222222" if is_hatched else "none"
        alpha = 0.78 if is_hatched else 0.92

        st_means, st_errs, st_badges = [], [], []
        pr_means, pr_errs = [], []

        for lvl in LEVEL_IDS:
            entry = cfgs.get(f"lvl{lvl}_balanced_{arch}_{mode}", {})
            k_conv = int(entry.get("k_converged", 0))
            n_seeds = int(entry.get("n_seeds", 8))

            cl_m = entry.get("clear_steps", {}).get("mean")
            cl_s = entry.get("clear_steps", {}).get("std")
            if k_conv > 0 and cl_m is not None:
                sd_val = float(cl_s or 0.0)
                st_means.append(float(cl_m))
                st_errs.append((min(sd_val, float(cl_m)), sd_val))
                st_badges.append(f"{k_conv}/{n_seeds}")
            else:
                st_means.append(0.0)
                st_errs.append((0.0, 0.0))
                st_badges.append("DNC")

            bp_m = float(entry.get("blind_eval_avg_progress", {}).get("mean", 0.0))
            bp_s = float(entry.get("blind_eval_avg_progress", {}).get("std", 0.0))
            pr_means.append(bp_m)
            pr_errs.append((min(bp_s, bp_m), min(bp_s, max(0.0, 100.0 - bp_m))))

        x_pos = x_indices + offsets[idx]

        bars_st = ax_steps.bar(
            x_pos,
            st_means,
            width=bar_width,
            color=color,
            hatch=hatch,
            edgecolor=edgecolor,
            linewidth=0.8,
            alpha=alpha,
            yerr=np.array(st_errs).T,
            capsize=3,
            label=legend_label,
        )
        for rect, (_lo, up), badge in zip(bars_st, st_errs, st_badges):
            pending_annotations.append((ax_steps, rect, up, badge))

        ax_prog.bar(
            x_pos,
            pr_means,
            width=bar_width,
            color=color,
            hatch=hatch,
            edgecolor=edgecolor,
            linewidth=0.8,
            alpha=alpha,
            yerr=np.array(pr_errs).T,
            capsize=3,
            label=legend_label,
        )

    y_max_st = max(ax_steps.get_ylim()[1], 450.0)
    ax_steps.set_ylim(0.0, y_max_st * 1.18)

    for ax, rect, err_up, badge in pending_annotations:
        y_top = ax.get_ylim()[1]
        x_center = rect.get_x() + rect.get_width() / 2.0
        if badge == "DNC":
            ax.text(
                x_center,
                0.02 * y_top,
                "DNC",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="#d62728",
                rotation=90,
            )
        else:
            ax.text(
                x_center,
                rect.get_height() + err_up + 0.02 * y_top,
                badge,
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#222222",
            )

    ax_steps.set_ylabel("Steps to Clear\n(Converging Seeds)", fontweight="bold")
    ax_steps.set_title("Steps to Clear (with k/8 Convergence) vs. 100-Seed Blind Avg Progress", pad=12)
    ax_steps.legend(loc="upper right", ncol=2, framealpha=0.92)

    ax_prog.set_ylim(0.0, 112.0)
    ax_prog.set_ylabel("100-Seed Blind Eval\nAvg Progress (%)", fontweight="bold")
    ax_prog.set_xticks(x_indices)
    ax_prog.set_xticklabels([f"Level {lvl}" for lvl in LEVEL_IDS], fontweight="bold", fontsize=11)
    ax_prog.set_xlabel("Curriculum Stage (Levels 1–7, Balanced Reward)", fontweight="bold")

    fig.suptitle(
        "Sample Efficiency & Blind Generalization Progress Across Levels 1–7",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.subplots_adjust(top=0.91, bottom=0.08, left=0.09, right=0.98, hspace=0.18)
    _save_figure(fig, save_pdf, save_png, "Fig. 4 (Sample Efficiency & Blind Progress L1-L7)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Section 7 Mario RL evaluation figures from v2 logs.")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--tables-json", type=Path, default=DEFAULT_TABLES_JSON)
    args = parser.parse_args()

    store = load_v2_trajectories(args.log_dir)
    print(f"Loaded {len(store)} v2 run trajectories from {args.log_dir}.")

    eval_dir: Path = args.eval_dir
    plot_fig1_reward_trajectories(
        store,
        eval_dir / "fig1_reward_trajectories.pdf",
        eval_dir / "fig1_reward_trajectories.png",
    )
    plot_fig2_balanced_overview(
        store,
        eval_dir / "fig2_balanced_overview.pdf",
        eval_dir / "fig2_balanced_overview.png",
    )
    plot_fig3_spotlight_l3_l4_l6(
        store,
        eval_dir / "fig3_spotlight_l3_l4_l6.pdf",
        eval_dir / "fig3_spotlight_l3_l4_l6.png",
    )
    plot_fig4_sample_efficiency(
        args.tables_json,
        eval_dir / "fig4_sample_efficiency.pdf",
        eval_dir / "fig4_sample_efficiency.png",
    )

    lncs_fig_dir = PROJECT_ROOT / "springer_lncs" / "figures"
    if lncs_fig_dir.exists():
        for stem in PAPER_FIG_STEMS:
            src_pdf = eval_dir / f"{stem}.pdf"
            if src_pdf.exists():
                shutil.copy(src_pdf, lncs_fig_dir / f"{stem}.pdf")
        print(f"  [OK] Synchronized {len(PAPER_FIG_STEMS)} PDF figures to {lncs_fig_dir}")


if __name__ == "__main__":
    main()

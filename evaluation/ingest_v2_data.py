"""
Mario RL Agent — Evaluation Data Ingestion & Synthesis Script
=============================================================
Ingests all train_*.log files in outputs/ across Levels 1–7, agents
(tabular, hybrid_expected), modes (curriculum, separate), rewards (balanced,
dense, sparse), and seeds (42–49).

Extracts:
1. Canonical Trained Win Rate (%)
2. Trained Reward
3. Steps to Clear
4. Discovered State Count
5. 100-Seed Blind Evaluation Win Rate (%) and Avg Progress (%)

Computes mean and sample standard deviation across seeds 42..49 and outputs:
- evaluation/paper_evaluation_tables.json (complete structured data)
- evaluation/paper_evaluation_tables.md (Markdown formatted tables)
- Prints Markdown summary of Tables 1–4 to stdout.
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DIR = PROJECT_ROOT / "outputs"
DEFAULT_JSON_OUT = PROJECT_ROOT / "evaluation" / "paper_evaluation_tables.json"
DEFAULT_MD_OUT = PROJECT_ROOT / "evaluation" / "paper_evaluation_tables.md"

LEVEL_IDS = [1, 2, 3, 4, 5, 6, 7]
AGENTS = ["tabular", "hybrid_expected"]
MODES = ["curriculum", "separate"]
REWARDS = ["balanced", "dense", "sparse"]
SEEDS = list(range(42, 50))


def compute_mean_std(values: List[float], ddof: int = 1) -> Tuple[float, float]:
    """Compute arithmetic mean and sample standard deviation."""
    if not values:
        return 0.0, 0.0
    arr = np.array(values, dtype=float)
    mean_val = float(np.mean(arr))
    if len(arr) > 1:
        std_val = float(np.std(arr, ddof=ddof))
    else:
        std_val = 0.0
    return mean_val, std_val


def parse_log_file(file_path: Path) -> Optional[Dict[str, Any]]:
    """Parse a single train_*.log file and extract evaluation metrics."""
    filename = file_path.name
    fn_pattern = re.compile(
        r"train_lvl(?P<lvl>\d+)_(?P<agent>[a-z_]+)_(?P<mode>curriculum|separate)_(?P<reward>balanced|dense|sparse)_seed(?P<seed>\d+)\.log"
    )
    m = fn_pattern.match(filename)
    if not m:
        return None

    lvl = int(m.group("lvl"))
    raw_agent = m.group("agent")
    agent = "hybrid_expected" if raw_agent == "hybrid" else raw_agent
    mode = m.group("mode")
    reward = m.group("reward")
    seed = int(m.group("seed"))

    if lvl not in LEVEL_IDS or agent not in AGENTS or seed not in SEEDS:
        return None

    with open(file_path, "r", encoding="utf-8", errors="ignore") as fp:
        content = fp.read()

    # 1. Summary comparison row
    m_row = re.search(
        r"Level " + str(lvl) + r"\s+(\d+(?:\.\d+)?)%\s+(\d+(?:\.\d+)?)%\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+(\S+)\s+(\S+)",
        content,
    )

    # 2. Blind Evaluation results
    m_blind = re.search(
        r"BlindSeeds\s*--\s*\d+/100\s*\((\d+(?:\.\d+)?)%\)\s*AvgProg:\s*(\d+(?:\.\d+)?)%",
        content,
    )
    if not m_blind:
        m_blind = re.search(
            r"\[Blind Eval\].*?\((\d+(?:\.\d+)?)%\)\s*\|\s*Avg Prog:\s*(\d+(?:\.\d+)?)%",
            content,
        )

    # 3. Discovered states
    state_matches = re.findall(r"Saved Q-table \((\d+) states\)", content)
    if not state_matches:
        state_matches = re.findall(r"States:\s*(\d+)/", content)
    states = int(state_matches[-1]) if state_matches else None

    if m_row:
        untrained_win = float(m_row.group(1))
        trained_win = float(m_row.group(2))
        untrained_r = float(m_row.group(3))
        trained_r = float(m_row.group(4))
        raw_clear = m_row.group(5)
        clear_steps = float(raw_clear) if raw_clear != "N/A" and float(raw_clear) > 0 else None
        items = float(m_row.group(6))
        is_finished = True
    else:
        # Fallback for runs without final summary table
        last_log = re.findall(r"Win50:\s*(\d+(?:\.\d+)?)%\s*\|\s*R:\s*([+-]?\d+(?:\.\d+)?)", content)
        if last_log:
            trained_win = float(last_log[-1][0])
            trained_r = float(last_log[-1][1])
        else:
            trained_win = 0.0
            trained_r = 0.0
        untrained_win = 0.0
        untrained_r = 0.0
        clear_steps = None
        items = 0.0
        is_finished = False

    if m_blind:
        blind_win = float(m_blind.group(1))
        blind_prog = float(m_blind.group(2))
    else:
        blind_win = 0.0
        blind_prog = 0.0

    return {
        "file": filename,
        "level": lvl,
        "agent": agent,
        "mode": mode,
        "reward": reward,
        "seed": seed,
        "is_finished": is_finished,
        "untrained_win_rate": untrained_win,
        "trained_win_rate": trained_win,
        "untrained_reward": untrained_r,
        "trained_reward": trained_r,
        "clear_steps": clear_steps,
        "discovered_states": states,
        "blind_eval_win_rate": blind_win,
        "blind_eval_avg_progress": blind_prog,
        "items_collected": items,
    }


def ingest_all_logs(log_dir: Path) -> List[Dict[str, Any]]:
    """Scan and ingest all log files in log_dir."""
    files = sorted(glob.glob(str(log_dir / "train_*.log")))
    records = []
    for f in files:
        rec = parse_log_file(Path(f))
        if rec:
            records.append(rec)
    return records


def aggregate_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate records by (level, reward, agent, mode) across seeds 42..49."""
    grouped = defaultdict(dict)
    for r in records:
        key = (r["level"], r["reward"], r["agent"], r["mode"])
        grouped[key][r["seed"]] = r

    aggregated = {}
    for lvl in LEVEL_IDS:
        for rew in REWARDS:
            for agent in AGENTS:
                for mode in MODES:
                    key = (lvl, rew, agent, mode)
                    seed_dict = grouped.get(key, {})
                    seeds_present = sorted(seed_dict.keys())
                    n_seeds = len(seeds_present)

                    trained_win_list = [seed_dict[s]["trained_win_rate"] for s in seeds_present]
                    trained_r_list = [seed_dict[s]["trained_reward"] for s in seeds_present]
                    states_list = [seed_dict[s]["discovered_states"] for s in seeds_present if seed_dict[s]["discovered_states"] is not None]
                    blind_win_list = [seed_dict[s]["blind_eval_win_rate"] for s in seeds_present]
                    blind_prog_list = [seed_dict[s]["blind_eval_avg_progress"] for s in seeds_present]

                    clear_steps_list = [seed_dict[s]["clear_steps"] for s in seeds_present if seed_dict[s]["clear_steps"] is not None]
                    k_conv = len(clear_steps_list)

                    win_m, win_s = compute_mean_std(trained_win_list)
                    r_m, r_s = compute_mean_std(trained_r_list)
                    st_m, st_s = compute_mean_std(states_list)
                    bwin_m, bwin_s = compute_mean_std(blind_win_list)
                    bprog_m, bprog_s = compute_mean_std(blind_prog_list)

                    if k_conv > 0:
                        cl_m, cl_s = compute_mean_std(clear_steps_list)
                    else:
                        cl_m, cl_s = None, None

                    cfg_id = f"lvl{lvl}_{rew}_{agent}_{mode}"
                    aggregated[cfg_id] = {
                        "level": lvl,
                        "reward": rew,
                        "agent": agent,
                        "mode": mode,
                        "n_seeds": n_seeds,
                        "seeds_present": seeds_present,
                        "k_converged": k_conv,
                        "trained_win_rate": {
                            "mean": round(win_m, 2),
                            "std": round(win_s, 2),
                            "values": trained_win_list,
                        },
                        "trained_reward": {
                            "mean": round(r_m, 2),
                            "std": round(r_s, 2),
                            "values": trained_r_list,
                        },
                        "clear_steps": {
                            "mean": round(cl_m, 2) if cl_m is not None else None,
                            "std": round(cl_s, 2) if cl_s is not None else None,
                            "values": clear_steps_list,
                        },
                        "discovered_states": {
                            "mean": round(st_m, 1),
                            "std": round(st_s, 1),
                            "values": states_list,
                        },
                        "blind_eval_win_rate": {
                            "mean": round(bwin_m, 2),
                            "std": round(bwin_s, 2),
                            "values": blind_win_list,
                        },
                        "blind_eval_avg_progress": {
                            "mean": round(bprog_m, 2),
                            "std": round(bprog_s, 2),
                            "values": blind_prog_list,
                        },
                    }
    return aggregated


def build_markdown_tables(aggregated: Dict[str, Any]) -> str:
    """Generate Markdown format for Tables 1–4."""
    md_lines = []
    md_lines.append("# Mario RL Agent — Quantitative Evaluation Tables (Levels 1–7)")
    md_lines.append("")
    md_lines.append(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | **Evaluation Scope**: Levels 1–7 | **Seeds**: `8` (`seed42–seed49`)")
    md_lines.append("")
    md_lines.append("---")
    md_lines.append("")

    # ==========================================
    # Table 1: Overall Win Rates
    # ==========================================
    md_lines.append("## Table 1 — Overall Win Rates Across Levels 1–7")
    md_lines.append("")
    md_lines.append("Shows Canonical Trained Win Rate (%) and 100-Seed Blind Evaluation Win Rate (%) as `Trained% ± SD% / Blind% ± SD%` across seeds 42..49. $\\Delta$ represents Hybrid Expected minus Tabular.")
    md_lines.append("")
    md_lines.append("| Level | Reward | Tabular Curr (Train / Blind) | Hybrid Curr (Train / Blind) | Δ Curr (Train) | Tabular Sep (Train / Blind) | Hybrid Sep (Train / Blind) | Δ Sep (Train) |")
    md_lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for lvl in LEVEL_IDS:
        for rew in REWARDS:
            rew_title = rew.capitalize()
            tc = aggregated.get(f"lvl{lvl}_{rew}_tabular_curriculum", {})
            hc = aggregated.get(f"lvl{lvl}_{rew}_hybrid_expected_curriculum", {})
            ts = aggregated.get(f"lvl{lvl}_{rew}_tabular_separate", {})
            hs = aggregated.get(f"lvl{lvl}_{rew}_hybrid_expected_separate", {})

            tc_tr_m = tc.get("trained_win_rate", {}).get("mean", 0.0)
            tc_tr_s = tc.get("trained_win_rate", {}).get("std", 0.0)
            tc_bl_m = tc.get("blind_eval_win_rate", {}).get("mean", 0.0)
            tc_bl_s = tc.get("blind_eval_win_rate", {}).get("std", 0.0)
            tc_cell = f"{tc_tr_m:.1f} ± {tc_tr_s:.1f}% / {tc_bl_m:.1f} ± {tc_bl_s:.1f}%"

            hc_tr_m = hc.get("trained_win_rate", {}).get("mean", 0.0)
            hc_tr_s = hc.get("trained_win_rate", {}).get("std", 0.0)
            hc_bl_m = hc.get("blind_eval_win_rate", {}).get("mean", 0.0)
            hc_bl_s = hc.get("blind_eval_win_rate", {}).get("std", 0.0)
            hc_cell = f"{hc_tr_m:.1f} ± {hc_tr_s:.1f}% / {hc_bl_m:.1f} ± {hc_bl_s:.1f}%"

            delta_curr = hc_tr_m - tc_tr_m
            delta_curr_str = f"{delta_curr:+.1f}%"

            ts_tr_m = ts.get("trained_win_rate", {}).get("mean", 0.0)
            ts_tr_s = ts.get("trained_win_rate", {}).get("std", 0.0)
            ts_bl_m = ts.get("blind_eval_win_rate", {}).get("mean", 0.0)
            ts_bl_s = ts.get("blind_eval_win_rate", {}).get("std", 0.0)
            ts_cell = f"{ts_tr_m:.1f} ± {ts_tr_s:.1f}% / {ts_bl_m:.1f} ± {ts_bl_s:.1f}%"

            hs_tr_m = hs.get("trained_win_rate", {}).get("mean", 0.0)
            hs_tr_s = hs.get("trained_win_rate", {}).get("std", 0.0)
            hs_bl_m = hs.get("blind_eval_win_rate", {}).get("mean", 0.0)
            hs_bl_s = hs.get("blind_eval_win_rate", {}).get("std", 0.0)
            hs_cell = f"{hs_tr_m:.1f} ± {hs_tr_s:.1f}% / {hs_bl_m:.1f} ± {hs_bl_s:.1f}%"

            delta_sep = hs_tr_m - ts_tr_m
            delta_sep_str = f"{delta_sep:+.1f}%"

            md_lines.append(
                f"| Level {lvl} | {rew_title} | {tc_cell} | {hc_cell} | {delta_curr_str} | {ts_cell} | {hs_cell} | {delta_sep_str} |"
            )

    md_lines.append("")
    md_lines.append("---")
    md_lines.append("")

    # ==========================================
    # Table 2: Sample Efficiency & Clear Steps
    # ==========================================
    md_lines.append("## Table 2 — Sample Efficiency, Clear Steps & Trained Reward (Balanced Only, Levels 1–7)")
    md_lines.append("")
    md_lines.append("Convergence rate ($k/8$), Clear Steps ($mean \\pm SD$ over converging seeds; DNC = Did Not Converge), Trained Reward ($mean \\pm SD$), and 100-Seed Blind Evaluation Avg Progress (%) under Balanced reward.")
    md_lines.append("")
    md_lines.append("| Level | Agent & Mode | Conv. (k/8) | Steps to Clear | Trained Reward | Blind Avg Progress |")
    md_lines.append("| :---: | :--- | :---: | :---: | :---: | :---: |")

    for lvl in LEVEL_IDS:
        configs = [
            ("Tabular Curriculum", f"lvl{lvl}_balanced_tabular_curriculum"),
            ("Tabular Separate", f"lvl{lvl}_balanced_tabular_separate"),
            ("Hybrid Expected Curriculum", f"lvl{lvl}_balanced_hybrid_expected_curriculum"),
            ("Hybrid Expected Separate", f"lvl{lvl}_balanced_hybrid_expected_separate"),
        ]
        for name, cfg_id in configs:
            cfg = aggregated.get(cfg_id, {})
            k_conv = cfg.get("k_converged", 0)
            n_s = cfg.get("n_seeds", 8)
            conv_str = f"{k_conv}/{n_s}"

            cl_m = cfg.get("clear_steps", {}).get("mean")
            cl_s = cfg.get("clear_steps", {}).get("std")
            if cl_m is not None:
                clear_str = f"{cl_m:.1f} ± {cl_s:.1f}" if cl_s is not None else f"{cl_m:.1f}"
            else:
                clear_str = "DNC"

            r_m = cfg.get("trained_reward", {}).get("mean", 0.0)
            r_s = cfg.get("trained_reward", {}).get("std", 0.0)
            rew_str = f"{r_m:+.1f} ± {r_s:.1f}"

            bp_m = cfg.get("blind_eval_avg_progress", {}).get("mean", 0.0)
            bp_s = cfg.get("blind_eval_avg_progress", {}).get("std", 0.0)
            prog_str = f"{bp_m:.1f} ± {bp_s:.1f}%"

            md_lines.append(f"| Level {lvl} | {name} | {conv_str} | {clear_str} | {rew_str} | {prog_str} |")

    md_lines.append("")
    md_lines.append("---")
    md_lines.append("")

    # ==========================================
    # Table 3: Discovered States & Complexity
    # ==========================================
    md_lines.append("## Table 3 — Discovered State Counts Across Levels 1–7")
    md_lines.append("")
    md_lines.append("Discovered state counts ($mean \\pm SD$) across all 7 stages and 3 reward profiles. Demonstrates the state-space explosion from 1D linear tracks to high-dimensional obstacle courses.")
    md_lines.append("")
    md_lines.append("| Level | Reward | Tabular Curriculum | Hybrid Curriculum | Tabular Separate | Hybrid Separate |")
    md_lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")

    for lvl in LEVEL_IDS:
        for rew in REWARDS:
            rew_title = rew.capitalize()
            tc = aggregated.get(f"lvl{lvl}_{rew}_tabular_curriculum", {}).get("discovered_states", {})
            hc = aggregated.get(f"lvl{lvl}_{rew}_hybrid_expected_curriculum", {}).get("discovered_states", {})
            ts = aggregated.get(f"lvl{lvl}_{rew}_tabular_separate", {}).get("discovered_states", {})
            hs = aggregated.get(f"lvl{lvl}_{rew}_hybrid_expected_separate", {}).get("discovered_states", {})

            tc_str = f"{tc.get('mean', 0.0):,.0f} ± {tc.get('std', 0.0):,.0f}" if tc else "N/A"
            hc_str = f"{hc.get('mean', 0.0):,.0f} ± {hc.get('std', 0.0):,.0f}" if hc else "N/A"
            ts_str = f"{ts.get('mean', 0.0):,.0f} ± {ts.get('std', 0.0):,.0f}" if ts else "N/A"
            hs_str = f"{hs.get('mean', 0.0):,.0f} ± {hs.get('std', 0.0):,.0f}" if hs else "N/A"

            md_lines.append(f"| Level {lvl} | {rew_title} | {tc_str} | {hc_str} | {ts_str} | {hs_str} |")

    md_lines.append("")
    md_lines.append("---")
    md_lines.append("")

    # ==========================================
    # Table 4: 100-Seed Blind Evaluation Benchmark
    # ==========================================
    md_lines.append("## Table 4 — 100-Seed Blind Evaluation Generalization Benchmark")
    md_lines.append("")
    md_lines.append("Evaluates policies with fixed greedy evaluation across 100 unseen procedural map seeds ($mean \\pm SD$ win rate % / mean avg progress %).")
    md_lines.append("")
    md_lines.append("| Level | Reward | Tabular Curr (WR / Prog) | Hybrid Curr (WR / Prog) | Tabular Sep (WR / Prog) | Hybrid Sep (WR / Prog) |")
    md_lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")

    for lvl in LEVEL_IDS:
        for rew in REWARDS:
            rew_title = rew.capitalize()
            tc = aggregated.get(f"lvl{lvl}_{rew}_tabular_curriculum", {})
            hc = aggregated.get(f"lvl{lvl}_{rew}_hybrid_expected_curriculum", {})
            ts = aggregated.get(f"lvl{lvl}_{rew}_tabular_separate", {})
            hs = aggregated.get(f"lvl{lvl}_{rew}_hybrid_expected_separate", {})

            def fmt_be(cfg):
                if not cfg:
                    return "N/A"
                wm = cfg.get("blind_eval_win_rate", {}).get("mean", 0.0)
                ws = cfg.get("blind_eval_win_rate", {}).get("std", 0.0)
                pm = cfg.get("blind_eval_avg_progress", {}).get("mean", 0.0)
                ps = cfg.get("blind_eval_avg_progress", {}).get("std", 0.0)
                return f"{wm:.1f}±{ws:.1f}% / {pm:.1f}±{ps:.1f}%"

            md_lines.append(
                f"| Level {lvl} | {rew_title} | {fmt_be(tc)} | {fmt_be(hc)} | {fmt_be(ts)} | {fmt_be(hs)} |"
            )

    md_lines.append("")
    return "\n".join(md_lines)


def main():
    parser = argparse.ArgumentParser(description="Ingest and synthesize evaluation data from outputs/.")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR, help="Path to outputs directory.")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON_OUT, help="Path to save output JSON.")
    parser.add_argument("--output-md", type=Path, default=DEFAULT_MD_OUT, help="Path to save output Markdown.")
    parser.add_argument("--print-summary", action="store_true", default=True, help="Print Markdown summary to stdout.")
    args = parser.parse_args()

    print(f"[Ingest] Scanning {args.log_dir}...")
    records = ingest_all_logs(args.log_dir)
    print(f"[Ingest] Ingested {len(records)} log files.")

    aggregated = aggregate_metrics(records)
    print(f"[Ingest] Aggregated {len(aggregated)} unique configurations.")

    md_summary = build_markdown_tables(aggregated)

    # Save JSON
    output_data = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "source_dir": str(args.log_dir),
            "total_runs_ingested": len(records),
            "levels": LEVEL_IDS,
            "agents": AGENTS,
            "modes": MODES,
            "rewards": REWARDS,
            "seeds": SEEDS,
        },
        "configurations": aggregated,
        "raw_records": records,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as fp:
        json.dump(output_data, fp, indent=2)
    print(f"[Ingest] Successfully wrote structured data to: {args.output_json}")

    # Save Markdown
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_md, "w", encoding="utf-8") as fp:
        fp.write(md_summary)
    print(f"[Ingest] Successfully wrote Markdown tables to: {args.output_md}")

    if args.print_summary:
        print("\n" + "=" * 80)
        print("                        MARKDOWN EVALUATION TABLES SUMMARY")
        print("=" * 80 + "\n")
        print(md_summary)


if __name__ == "__main__":
    main()

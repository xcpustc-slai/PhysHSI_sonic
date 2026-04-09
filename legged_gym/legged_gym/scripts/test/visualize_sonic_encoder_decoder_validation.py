#!/usr/bin/env python3
"""Visualize the Sonic encoder+decoder validation results.

This script reads:
  - sonic_encoder_decoder_validation_candidates.csv
  - sonic_encoder_decoder_validation_report.csv

and generates a small set of PNG figures for quick inspection.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_BASE = Path("/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test")
DEFAULT_CANDIDATE_CSV = DEFAULT_BASE / "sonic_encoder_decoder_validation_candidates.csv"
DEFAULT_REPORT_CSV = DEFAULT_BASE / "sonic_encoder_decoder_validation_report.csv"
DEFAULT_OUTPUT_DIR = DEFAULT_BASE / "sonic_encoder_decoder_validation_plots"


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize Sonic encoder+decoder validation results.")
    parser.add_argument("--candidate-csv", default=str(DEFAULT_CANDIDATE_CSV), help="Candidate ranking CSV path.")
    parser.add_argument("--report-csv", default=str(DEFAULT_REPORT_CSV), help="Per-frame validation report CSV path.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory to save PNG figures.")
    return parser.parse_args()


def read_csv_rows(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_float_array(rows, key):
    return np.asarray([float(row[key]) for row in rows], dtype=np.float64)


def to_int_array(rows, key):
    return np.asarray([int(row[key]) for row in rows], dtype=np.int64)


def plot_candidate_ranking(candidate_rows, output_path):
    labels = [f"{row['motion_name']} @ {row['init_log_index']}" for row in candidate_rows]
    token_mae = to_float_array(candidate_rows, "token_mae_mean")
    token_max = to_float_array(candidate_rows, "token_max_abs_mean")

    x = np.arange(len(candidate_rows))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width / 2, token_mae, width=width, label="token_mae_mean")
    ax.bar(x + width / 2, token_max, width=width, label="token_max_abs_mean")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Error")
    ax.set_title("B Validation: Candidate Reference Ranking")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_framewise_errors(report_rows, output_path):
    ref_frame = to_int_array(report_rows, "reference_frame")
    token_mae = to_float_array(report_rows, "token_mae")
    token_max = to_float_array(report_rows, "token_max_abs")
    action_max = to_float_array(report_rows, "action_max_abs")
    qtarget_max = to_float_array(report_rows, "qtarget_max_abs")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(ref_frame, token_mae, label="token_mae", linewidth=1.4)
    axes[0].plot(ref_frame, token_max, label="token_max_abs", linewidth=1.2)
    axes[0].set_ylabel("Token Error")
    axes[0].set_title("B Validation: Framewise Encoder Error")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(ref_frame, action_max, label="action_max_abs", linewidth=1.2)
    axes[1].plot(ref_frame, qtarget_max, label="qtarget_max_abs", linewidth=1.2)
    axes[1].set_xlabel("Reference Frame")
    axes[1].set_ylabel("Decoder / Target Error")
    axes[1].set_title("B Validation: Framewise Decoder Error")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_error_histograms(report_rows, output_path):
    token_max = to_float_array(report_rows, "token_max_abs")
    action_max = to_float_array(report_rows, "action_max_abs")
    qtarget_max = to_float_array(report_rows, "qtarget_max_abs")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    series = [
        (token_max, "token_max_abs"),
        (action_max, "action_max_abs"),
        (qtarget_max, "qtarget_max_abs"),
    ]
    for ax, (data, title) in zip(axes, series):
        ax.hist(data, bins=30)
        ax.set_title(title)
        ax.set_xlabel("Error")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_worst_frames(report_rows, output_path, top_k=20):
    ranked = sorted(report_rows, key=lambda row: float(row["qtarget_max_abs"]), reverse=True)[:top_k]
    labels = [f"{row['reference_frame']}" for row in ranked]
    qtarget_max = np.asarray([float(row["qtarget_max_abs"]) for row in ranked], dtype=np.float64)
    action_max = np.asarray([float(row["action_max_abs"]) for row in ranked], dtype=np.float64)

    x = np.arange(len(ranked))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width / 2, action_max, width=width, label="action_max_abs")
    ax.bar(x + width / 2, qtarget_max, width=width, label="qtarget_max_abs")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel("Reference Frame")
    ax.set_ylabel("Error")
    ax.set_title("B Validation: Worst Frames by qtarget_max_abs")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    candidate_rows = read_csv_rows(args.candidate_csv)
    report_rows = read_csv_rows(args.report_csv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_candidate_ranking(candidate_rows, output_dir / "candidate_ranking.png")
    plot_framewise_errors(report_rows, output_dir / "framewise_errors.png")
    plot_error_histograms(report_rows, output_dir / "error_histograms.png")
    plot_worst_frames(report_rows, output_dir / "worst_frames.png")

    print("Saved plots:")
    print(f"  - {output_dir / 'candidate_ranking.png'}")
    print(f"  - {output_dir / 'framewise_errors.png'}")
    print(f"  - {output_dir / 'error_histograms.png'}")
    print(f"  - {output_dir / 'worst_frames.png'}")


if __name__ == "__main__":
    main()

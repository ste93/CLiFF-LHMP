import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_results(path):
    df = pd.read_csv(path)
    return df


def summarize_results(df, title):
    print(f"\n=== Summary for {title} ===")
    print(f"Rows: {len(df)}")
    if "person_id" in df.columns:
        print(f"Unique persons: {df['person_id'].nunique()}")
        print(f"Person id range: {df['person_id'].min()} to {df['person_id'].max()}")
    for column in ["ADE_mean", "ADE_min", "FDE_mean", "FDE_min", "top_k_ADE"]:
        if column in df.columns:
            print(f"{column}: mean={df[column].mean():.3f}, min={df[column].min():.3f}, max={df[column].max():.3f}")


def plot_aggregate(df, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 6))

    if "predict_horizon" not in df.columns:
        raise ValueError("predict_horizon column is required for plotting")

    grouped = df.groupby("predict_horizon").mean()
    if "ADE_mean" in grouped.columns:
        ax.plot(grouped.index, grouped["ADE_mean"], label="ADE_mean", marker="o")
    if "FDE_mean" in grouped.columns:
        ax.plot(grouped.index, grouped["FDE_mean"], label="FDE_mean", marker="o")
    if "top_k_ADE" in grouped.columns:
        ax.plot(grouped.index, grouped["top_k_ADE"], label="top_k_ADE", marker="o")
    ax.set_xlabel("Predict horizon")
    ax.set_ylabel("Error (m)")
    ax.set_title("Average errors by prediction horizon")
    ax.grid(True)
    ax.legend()
    return ax


def plot_person(df, person_id, ax=None):
    person_df = df[df["person_id"] == person_id]
    if person_df.empty:
        raise ValueError(f"No data found for person_id={person_id}")
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 6))
    ax.plot(person_df["predict_horizon"], person_df["ADE_mean"], label="ADE_mean", marker="o")
    ax.plot(person_df["predict_horizon"], person_df["FDE_mean"], label="FDE_mean", marker="o")
    ax.set_xlabel("Predict horizon")
    ax.set_ylabel("Error (m)")
    ax.set_title(f"Person {person_id} error vs horizon")
    ax.grid(True)
    ax.legend()
    return ax


def main():
    parser = argparse.ArgumentParser(description="Display ADE/FDE results from CLiFF-LHMP output CSVs")
    parser.add_argument("--results", type=Path, default=Path("results/madama_results.csv"), help="Path to aggregate results CSV")
    parser.add_argument("--track", type=Path, default=Path("results/madama_track_results.csv"), help="Path to track-level results CSV")
    parser.add_argument("--person-id", type=int, help="Optional person_id to plot from track results")
    parser.add_argument("--save-plot", type=Path, help="Optional path to save the generated plot image")
    args = parser.parse_args()

    if not args.results.exists():
        raise FileNotFoundError(f"Results file not found: {args.results}")

    results_df = load_results(args.results)
    summarize_results(results_df, args.results)

    if args.track.exists():
        track_df = load_results(args.track)
        summarize_results(track_df, args.track)
    else:
        track_df = None
        print(f"Track results file not found: {args.track}")

    fig, axes = plt.subplots(1, 2 if args.person_id and track_df is not None else 1, figsize=(14, 6))
    if not isinstance(axes, (list, tuple)):
        axes = [axes]

    plot_aggregate(results_df, ax=axes[0])

    if args.person_id is not None and track_df is not None:
        plot_person(track_df, args.person_id, ax=axes[1])

    plt.tight_layout()
    if args.save_plot:
        fig.savefig(args.save_plot, dpi=200)
        print(f"Saved plot to {args.save_plot}")
    plt.show()


if __name__ == "__main__":
    main()

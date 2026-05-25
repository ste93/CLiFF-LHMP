import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import utils


def get_dataset_config(dataset_name):
    dataset_name = dataset_name.lower()
    if dataset_name == "atc":
        return {
            "data_file": Path("dataset/atc/atc-20121031_2.5_ds.csv"),
            "map_file": Path("maps/atc.jpg"),
            "fig_size": [-60, 80, -40, 20],
            "origin": "upper",
            "reader": utils.read_human_traj_data,
        }
    if dataset_name == "thor1":
        return {
            "data_file": Path("dataset/thor1/exp-1-run-2.csv"),
            "map_file": Path("maps/thor1.png"),
            "fig_size": [-11, 12, -10, 13.5],
            "origin": "upper",
            "reader": utils.read_thor_human_traj_data,
        }
    if dataset_name == "thor3":
        return {
            "data_file": Path("dataset/thor3/exp-3-run-2.csv"),
            "map_file": Path("maps/thor3.png"),
            "fig_size": [-11, 12, -10, 13.5],
            "origin": "upper",
            "reader": utils.read_thor_human_traj_data,
        }
    if dataset_name == "madama":
        return {
            "data_file": Path("dataset/madama/split_data_random/madama_2024_06_test.csv"),
            "map_file": Path("maps/madama.png"),
            "fig_size": [-4, 28, -37, 9],
            "origin": "upper",
            "reader": utils.read_thor_human_traj_data,
        }
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def load_data(data_file, reader):
    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")
    data = reader(data_file)
    if isinstance(data, pd.DataFrame):
        return data
    return pd.DataFrame(data, columns=["time", "person_id", "x", "y", "velocity", "motion_angle"])


def plot_all_persons(data, map_file, fig_size, origin, person_limit=None):
    img = plt.imread(map_file)
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, extent=fig_size, origin=origin)

    person_ids = data["person_id"].unique()
    num_persons = len(person_ids)
    colors = plt.cm.nipy_spectral(np.linspace(0, 1, num_persons))

    legend_handles = []
    for i, person_id in enumerate(person_ids):
        person_data = data[data["person_id"] == person_id]
        ax.plot(person_data["x"], person_data["y"], color=colors[i], linewidth=1.0, alpha=0.6)
        if person_limit is not None and i < person_limit:
            legend_handles.append(
                plt.Line2D([0], [0], color=colors[i], lw=2, label=str(person_id))
            )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{num_persons} detected persons on {map_file.name}")
    ax.set_xlim(fig_size[0], fig_size[1])
    ax.set_ylim(fig_size[2], fig_size[3])
    ax.grid(False)

    if legend_handles:
        ax.legend(handles=legend_handles, title="Sample person IDs", bbox_to_anchor=(1.05, 1), loc="upper left")

    return num_persons


def main():
    parser = argparse.ArgumentParser(description="Display all detected persons on the map")
    parser.add_argument("--dataset", choices=["atc", "thor1", "thor3", "madama"], default="madama")
    parser.add_argument("--data-file", type=Path, help="Optional custom dataset path")
    parser.add_argument("--map-file", type=Path, help="Optional custom map image path")
    parser.add_argument("--origin", choices=["upper", "lower"], help="Override image origin for plotting")
    parser.add_argument("--person-limit", type=int, default=15, help="Number of sample person IDs to label in the legend")
    parser.add_argument("--save-plot", type=Path, help="Optional path to save the generated plot")
    args = parser.parse_args()

    config = get_dataset_config(args.dataset)
    if args.data_file:
        config["data_file"] = args.data_file
    if args.map_file:
        config["map_file"] = args.map_file
    if args.origin:
        config["origin"] = args.origin

    data = load_data(config["data_file"], config["reader"])
    num_persons = plot_all_persons(data, config["map_file"], config["fig_size"], config["origin"], person_limit=args.person_limit)

    print(f"Loaded {len(data)} points from {config['data_file']}")
    print(f"Detected {num_persons} unique person IDs")

    if args.save_plot:
        plt.savefig(args.save_plot, dpi=200, bbox_inches="tight")
        print(f"Saved plot to {args.save_plot}")
    plt.show()


if __name__ == "__main__":
    main()

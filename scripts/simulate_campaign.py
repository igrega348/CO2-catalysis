"""
Run (or simulate) an active-learning campaign step by step, suggesting the
next experiment and recording/plotting results as they come in. This rounds the
suggested experiments to 1 decimal place, and rounds the simulated lab results
to 6 decimal places.

Extra YAML config keys (on top of carbondriver.config.default_config):

run_name: ./sim_campaign
property_name: "FE (Eth)"
data_file: "../data.xlsx"
sheets: null
models: ["GP+Ph"]
input_labels: ["Hotplate temperature (catalyst)", "Ink mass"]
bounds: [[30, 20], [150, 100]]
simulation: true  # if false, prompt for real measurements instead of interpolating
n_replicates: 1
use_zlt: false
n_experiments: 10
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.interpolate import LinearNDInterpolator
import argparse
from itertools import product

from carbondriver import GDEOptimizer
from carbondriver.loaders import (
    DEFAULT_ELECTRODE_AREA_CM2,
    Ag_DENSITY,
    load_campaign_data,
)

eps = 20  # small value to avoid extrapolation in the corners

DEFAULT_ELECTRODE_AREA_CM2 = 4


def converter(
    df, direction="to_zlt", electrode_area_cm2: float = DEFAULT_ELECTRODE_AREA_CM2
):

    area = electrode_area_cm2  # cm^2
    A = area * 1e-4  # m^2

    if direction == "to_zlt":
        mass = df["Ink mass"] * 1e-6  # kg
        thickness = (mass / Ag_DENSITY) / A  # m
        df["zero_eps_thickness"] = thickness
        df = df.drop("Ink mass", axis=len(df.axes) - 1)
    elif direction == "from_zlt":
        df["Ink mass"] = df["zero_eps_thickness"] * A * Ag_DENSITY * 1e6  # kg
        df = df.drop("zero_eps_thickness", axis=len(df.axes) - 1)

    return df


def plot_sweeps(gde, new_data, gde_input_labels, gde_bounds, property_name, n_mc=10, n_pts=100):
    """Sweep each input label (others fixed at new_data) and plot predicted FE and
    acquisition value; with dropout each forward pass differs, so run n_mc times
    and shade the min-max range. X-axis normalized to [0, 1] per-feature bounds."""

    frac = np.linspace(0, 1, n_pts)
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    for sweep_idx, sweep_label in enumerate(gde_input_labels):
        sweep_x = gde_bounds[0, sweep_idx] + frac * (gde_bounds[1, sweep_idx] - gde_bounds[0, sweep_idx]).numpy()
        sweep_df = pd.concat([new_data.iloc[[0]]] * n_pts, ignore_index=True)
        sweep_df[sweep_label] = sweep_x.numpy()

        pred = np.stack([gde.predict(sweep_df)[0][property_name].to_numpy() for _ in range(n_mc)])
        acq = np.stack([gde.acquisition_value(sweep_df)["acquisition"].to_numpy() for _ in range(n_mc)])

        line, = ax1.plot(frac, pred.mean(axis=0), label=sweep_label)
        ax1.fill_between(frac, pred.min(axis=0), pred.max(axis=0), alpha=0.3, color=line.get_color())
        ax2.plot(frac, acq.mean(axis=0), color=line.get_color())
        ax2.fill_between(frac, acq.min(axis=0), acq.max(axis=0), alpha=0.3, color=line.get_color())
    ax1.set_ylabel(property_name)
    ax1.legend()
    ax2.set_ylabel("Acquisition value")
    ax2.set_xlabel("Fraction of bounds")
    plt.show()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Simulate a campaign")
    parser.add_argument("config", type=str, help="Path to YAML config file")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    data_file = config.get("data_file", None)
    if data_file is not None:
        p = Path(data_file)
        data_file = p if p.is_absolute() else Path(__file__).resolve().parent / p

    property_name = config["property_name"]
    input_labels = config.get("input_labels", ["Hotplate temperature (catalyst)", "Ink mass"])
    bounds = torch.tensor(config.get("bounds", [[30, 20], [150, 100]]), dtype=torch.float32)
    # Only the Ph and GP+Ph models expect zero-eps-thickness inputs
    use_zlt = config.get("use_zlt", False)

    df, init_triplets = load_campaign_data(
        file=data_file, sheets=config.get("sheets", None), convert_to_zlt=False,
        input_cols=input_labels
    )

    df_triplet_means = df.groupby("triplet").mean()

    if config.get("simulation", True):
        xy = df_triplet_means[input_labels].to_numpy()
        z = df_triplet_means[property_name].to_numpy()
        
        corners = np.array(list(product(*(bounds.T + np.array([-eps, eps])).tolist())))
        
        xy = np.vstack([xy, corners])
        z = np.hstack([z, np.zeros(len(corners))])
        
        lab_simulator = LinearNDInterpolator(xy, z)

        if len(input_labels) == 2:
            # Just plotting the interpolation surface
            X = np.linspace(bounds[0, 0], bounds[1, 0], 300)
            Y = np.linspace(bounds[0, 1], bounds[1, 1], 300)
            
            X, Y = np.meshgrid(X, Y)  # 2D grid for interpolation
            Z = lab_simulator(X, Y)
            
            ax = plt.axes(projection='3d')
            ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none')
            ax.scatter(
                df_triplet_means.loc[:, input_labels[0]].to_numpy(),
                df_triplet_means.loc[:, input_labels[1]].to_numpy(),
                df_triplet_means.loc[:, property_name].to_numpy(),
                "ok",
                label="input point",
            )
            ax.set_zlim(0, 1)
            plt.legend()
            # plt.axis("equal")
            plt.show()

    # Simulated campaign

    # df, init_triplets = load_campaign_data("simulated_campaign_results.xlsx", convert_to_zlt = False) # TMP

    data = df[df["triplet"].isin(init_triplets)]
    starting_df = converter(data.copy(), "to_zlt") if use_zlt else data.copy()
    data["Type"] = "init"
    data = data.drop(columns=["triplet"])
    data[property_name] = data[property_name] * 100

    data.to_csv("simulated_campaign_start.csv", index=False)

    if use_zlt:
        gde_input_labels = [input_labels[0], "zero_eps_thickness"]
        gde_bounds = torch.tensor(
            converter(
                pd.DataFrame(bounds.numpy(), columns=input_labels), "to_zlt"
            ).to_numpy(),
            dtype=torch.float32,
        )
    else:
        gde_input_labels = input_labels
        gde_bounds = bounds

    print("Bounds:\n", gde_bounds)
    print("Starting data:\n", starting_df)

    gde = GDEOptimizer(
        config["models"][0],
        acquisition=config.get("acquisition", "UCB"),
        config=config,
        output_dir=config.get("run_name", "./sim_campaign"),
        input_labels=gde_input_labels,
        bounds=gde_bounds,
        quantity=property_name,
        output_labels=[property_name],
    )

    new_data = starting_df.copy()

    for i in range(config.get("n_experiments", 10)):

        ei, new_data = gde.step(new_data)

        new_data = new_data.to_frame().T.round(decimals=1)

        if config.get("make_plots", False):
            plot_sweeps(gde, new_data, gde_input_labels, gde_bounds, property_name)

        new_data = new_data.loc[new_data.index.repeat(config.get("n_replicates", 1))].reset_index(drop=True)
        
        new_data_converted = converter(new_data, "from_zlt").copy() if use_zlt else new_data.copy()

        print(f"Step {i+1}: Suggested experiment:")
        print(new_data_converted.iloc[0])
        
        if config.get("simulation", True):
            new_data[property_name] = np.round(float(lab_simulator(*new_data_converted.iloc[0].to_numpy())), decimals=6)
        else:
            for i in new_data.index:
                new_data.loc[i, property_name] = float(input(f"Result in %:")) / 100
        
        print("Sim lab result:")
        print(new_data[property_name])
        print("Acquisition function value:", ei)

        new_data_converted[property_name] = new_data[property_name] * 100
        new_data_converted["Type"] = "simulated"
        data = pd.concat([data, new_data_converted], axis=0)
        
    data = data.reset_index(drop=True)
    data = pd.concat(
        [pd.DataFrame(np.zeros((1, data.shape[1])), columns=data.columns), data], axis=0
    )
    data.index.name = "Sample ID"
    output_dir = Path(config.get("run_name", "./sim_campaign"))
    output_dir.mkdir(parents=True, exist_ok=True)
    data.to_excel(config.get("run_name", "./sim_campaign") + "/simulated_campaign_results.xlsx", index=True)

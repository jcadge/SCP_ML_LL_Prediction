import os
import multiprocessing as mp
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson
from scipy.interpolate import interp1d
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr


def read_property_file(filepath):
    data = {}
    with open(filepath, 'r') as file:
        for line in file:
            if ':' in line:
                name, value = line.strip().split(':')
                data[name.strip()] = float(value.strip())
    return data


def read_xvg_potential(filepath):
    angles, potentials = [], []
    with open(filepath, 'r') as file:
        for line in file:
            if line.startswith('#') or line.startswith('@'):
                continue
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    angles.append(float(parts[0]))
                    potentials.append(float(parts[1]))
                except ValueError:
                    continue
    return np.array(angles), np.array(potentials)


def potential_to_boltzmann_radians(angles_degrees, potential_ev, temperature=300):
    angles_rad = np.radians(angles_degrees)
    k_B = 8.617333262145e-5  # eV/K
    boltzmann = np.exp(-potential_ev / (k_B * temperature))
    probability = boltzmann / simpson(boltzmann, angles_rad)
    return angles_rad, probability


def get_dimer_distribution_radians(monomer1, monomer2, DATA_DIR, temperature=300):
    file1 = DATA_DIR / flatness_dir / f"{monomer1}_{monomer2}" / f"{monomer1}_{monomer2}.xvg"
    file2 = DATA_DIR / flatness_dir / f"{monomer2}_{monomer1}" / f"{monomer2}_{monomer1}.xvg"
    
    if file1.exists():
        filepath = file1
    elif file2.exists():
        filepath = file2
    else:
        raise FileNotFoundError(f"No potential file found for dimer {monomer1}-{monomer2}")
    
    angles_deg, potential = read_xvg_potential(filepath)
    return potential_to_boltzmann_radians(angles_deg, potential, temperature)


def integrate(P1_2, P2_3, angles):
    n_points = len(angles)
    P1_3 = np.zeros_like(P1_2)
    for i, theta in enumerate(angles):
        shifted_angles = np.mod(theta - angles + np.pi, 2 * np.pi) - np.pi
        P2_3_values = np.interp(shifted_angles, angles, P2_3, left=0, right=0)
        integrand = P1_2 * P2_3_values
        P1_3[i] = simpson(integrand, angles)
    P1_3 /= simpson(P1_3, angles)
    return P1_3


def calculate_ratio(P1_n, angles, flat_angle_deg=30):
    # Convert to radians
    deg_to_rad = np.pi / 180
    angle_cut = flat_angle_deg * deg_to_rad
    angle_opposite = (180 - flat_angle_deg) * deg_to_rad

    # Wrap angles to [-pi, pi]
    angles = np.mod(angles + np.pi, 2 * np.pi) - np.pi

    def integrate_sorted(y, x):
        if len(y) < 2:
            return 0.0
        order = np.argsort(x)
        return simpson(y[order], x[order])

    # Define regions
    idx_central = np.where((angles >= -angle_cut) & (angles <= angle_cut))[0]
    idx_lower = np.where(angles <= -angle_opposite)[0]
    idx_upper = np.where(angles >= angle_opposite)[0]

    # Integrate regions
    area_central = integrate_sorted(P1_n[idx_central], angles[idx_central])
    area_lower = integrate_sorted(P1_n[idx_lower], angles[idx_lower])
    area_upper = integrate_sorted(P1_n[idx_upper], angles[idx_upper])

    total_area = integrate_sorted(P1_n, angles)

    ratio = (area_central + area_lower + area_upper) / total_area
    return ratio


def compute_lpp_for_polymer(name, DATA_DIR, degree=10, plot=False):
    monomers = name.split('_')
    polymer = monomers * degree

    length_raw = read_property_file(DATA_DIR / "lengths.txt")
    polymer_length = [length_raw[each] for each in polymer]
    polymer_length_cumsum = np.cumsum(polymer_length)
    polymer_length_cumsum_dense = np.linspace(polymer_length_cumsum[:-1].min(),
                                              polymer_length_cumsum[:-1].max(), 1000)

    # Get dimer distributions
    dimer_distributions = []
    angles_rad = np.linspace(-np.pi, np.pi, 360)
    for i in range(len(polymer) - 1):
        angles, P = get_dimer_distribution_radians(polymer[i], polymer[i + 1], DATA_DIR)
        P_common = np.interp(angles_rad, angles, P, left=0, right=0)
        P_common /= simpson(P_common, angles_rad)
        dimer_distributions.append(P_common)

    # Build up chain by convolution and compute ratios
    dimer_integrals = []
    ratio_flat = []
    current_P = dimer_distributions[0]
    for i in range(1, len(dimer_distributions)):
        current_P = integrate(current_P, dimer_distributions[i], angles_rad)
        dimer_integrals.append(current_P)
        ratio_flat.append(calculate_ratio(current_P, angles_rad))
        if plot:
            plt.plot(angles_rad, current_P)

    if plot:
        plt.show()

    # Add final ratio
    ratio_flat.append(calculate_ratio(dimer_integrals[-1], angles_rad))

    # Interpolate ratio vs polymer length
    spline = interp1d(polymer_length_cumsum[:-1], ratio_flat, kind='linear')
    ratio_flat_dense = spline(polymer_length_cumsum_dense)

    # Find where ratio first drops below 0.5
    for idx, val in enumerate(ratio_flat_dense):
        if val < 0.5:
            return polymer_length_cumsum_dense[idx]
    return polymer_length_cumsum[-1]


# ---------------------------------------------------
# Read dataset.txt and compute lpp for all polymers
# ---------------------------------------------------

DATA_DIR = Path("data")
dataset_file = DATA_DIR / "all_repeat_unit_combinations.txt"

flatness_dir = "flatness"  # Define the flatness directory name


def _compute_one(name):
    """Module-level worker so it can be pickled and run in a separate process."""
    try:
        return name, compute_lpp_for_polymer(name, DATA_DIR), None
    except Exception as e:
        return name, None, str(e)


if __name__ == "__main__":
    names = []
    with open(dataset_file, 'r') as f:
        for line in f:
            if ':' in line:
                names.append(line.split(':')[0].strip())

    n_workers = os.cpu_count() or 1
    chunksize = max(1, len(names) // (n_workers * 20))

    LPP = {}
    with mp.Pool(processes=n_workers) as pool:
        for name, lpp, err in pool.imap(_compute_one, names, chunksize=chunksize):
            if err is None:
                LPP[name] = lpp
                print(f"{name}: {lpp:.3f}")
            else:
                print(f"Skipping {name}: {err}")

    with open(DATA_DIR / "LPP_all_combinations.txt", 'w') as f:
        for name, lpp in LPP.items():
            f.write(f"{name}: {lpp:.3f}\n")

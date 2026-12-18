import pandas as pd
import numpy as np
from scipy.stats import gmean
from pathlib import Path

def generate_dataframe(file_path) -> pd.DataFrame:
    """
    Reads the computed LL txt file, generates a list of monomers and pairs of monomers.
    
    Args:
        file_path (str): The path to the TXT file.
    
    Returns:
        pd.DataFrame: A DataFrame containing the data from the TXT file.
    """
    df = pd.read_csv(file_path, sep=":", header=None, names=['Monomers', 'LL'])
    
    # extract all the individual monomers from the 'Monomers' column
    df['Monomer_List'] = df['Monomers'].str.split('_')

    # extract all adjacent monomer pairs + include (start, end) as an additional pair
    df['Monomer_Pairs'] = df['Monomer_List'].apply(
        lambda x: (
            [(x[i], x[i+1]) for i in range(len(x)-1)] + [(x[0], x[-1])]
            if len(x) > 1
            else [(x[0], x[0])]
        )
    )

    return df

def read_features(file_path) -> dict:
    """
    Reads the features from a TXT file and returns them as a dictionary.
    
    Args:
        file_path (str): The path to the TXT file.
    
    Returns:
        dict: A dictionary containing the features from the TXT file.
    """
    features_dict = {}
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split(':')
            if len(parts) == 2:
                features_dict[parts[0].strip()] = float(parts[1].strip())

    return features_dict


def number_monomers(monomer_list) -> int:
    """
    Calculates the number of monomers in the repeat unit

    Args:
        monomer_list (list): A list of monomers in the repeat unit

    Returns:
        int: The number of monomers in the repeat unit
    """
    return len(monomer_list)


def repeat_unit_length(monomer_list, lengths_dict) -> float:
    """
    Calculates the length of the repeat unit from the lengths of the individual monomers in lengths.txt

    Args:
        monomer_list (list): A list of monomers in the repeat unit
        lengths_dict (dict): A dictionary containing the lengths of the monomers

    Returns:
        float: The length of the repeat unit
    """
    return sum(lengths_dict.get(monomer, 0) for monomer in monomer_list)


def linear_absolute_dipole_density(monomer_list, dipole_dict, lengths_dict) -> float:
    """
    Calculates the linear absolute dipole density of the repeat unit from the dipole moments and lengths of the individual monomers in dipole.txt and lengths.txt

    Args:
        monomer_list (list): A list of monomers in the repeat unit
        dipole_dict (dict): A dictionary containing the dipole moments of the monomers
        lengths_dict (dict): A dictionary containing the lengths of the monomers

    Returns:
        float: The linear absolute dipole density of the repeat unit
    """
    total_dipole = sum(dipole_dict.get(monomer, 0) for monomer in monomer_list)
    total_length = sum(lengths_dict.get(monomer, 0) for monomer in monomer_list)
    return abs(total_dipole) / total_length if total_length > 0 else None


def max_homo(monomer_list, homo_dict) -> float:
    """
    Calculates the maximum HOMO energy (least negative) for the monomer list

    Args:
        monomer_list (list): A list of monomers in the repeat unit
        homo_dict (dict): A dictionary containing the HOMO energies of the monomers

    Returns:
        float: The maximum HOMO energy (least negative) for the monomer list
    """
    homo_values = [homo_dict.get(monomer, 0) for monomer in monomer_list]
    return max(homo_values)  # this produces the least negative HOMO value


def hole_tunneling_barrier(monomer_list, homo_dict) -> float:
    """
    Calculates the hole tunneling barrier across the repeat unit, calculated from the difference in the max HOMO and the min HOMO energy

    Args:
        monomer_list (list): A list of monomers in the repeat unit
        homo_dict (dict): A dictionary containing the HOMO energies of the monomers

    Returns:
        float: The hole tunneling barrier across the repeat unit
    """
    homo_values = [homo_dict.get(monomer, 0) for monomer in monomer_list]
    return max(homo_values) - min(homo_values)


def through_bond_coupling(monomer_list, transmission_dict) -> float:
    """
    Calculates the through-bond coupling from transmission.txt - this is the geometric mean of the transmission values for the monomers in the list

    Args:
        monomer_list (list): A list of monomers in the repeat unit
        transmission_dict (dict): A dictionary containing the transmission values of the monomers

    Returns:
        float: The through-bond coupling of the repeat unit
    """
    transmission_values = [transmission_dict.get(monomer, 0) for monomer in monomer_list]
    return -gmean(np.abs(transmission_values)) if transmission_values else None


def planarity_persistence_length(path_to_data, features_df) -> pd.DataFrame:
    """
    Reads input from an external calculation and adds it to the features dataframe

    Args:
        path_to_data (str): The path to the external calculation data
        features_df (pd.DataFrame): The features dataframe to update

    Returns:
        pd.DataFrame: The updated features dataframe
    """
    path = Path(path_to_data)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path_to_data}")
    
    # open the file as a dataframe
    df = pd.read_csv(path, sep=":", header=None, names=['Monomers', "LPP"])

    # map this onto the features dataframe
    features_df = features_df.merge(df, how='left', left_on='Monomers', right_on='Monomers')
    return features_df


def main():
    DATA_DIR = Path("./data")

    df = generate_dataframe(DATA_DIR / 'all_repeat_unit_combinations.txt')

    dipoles = read_features(DATA_DIR / 'dipole.txt')
    flatness = read_features(DATA_DIR / 'flatness.txt')
    homo = read_features(DATA_DIR / 'HOMO.txt')
    lengths = read_features(DATA_DIR / 'lengths.txt')
    transmissions = read_features(DATA_DIR / 'transmission.txt')

    df["Num_Monomers"] = df['Monomer_List'].apply(number_monomers)
    df["Repeat_Unit_Length"] = df['Monomer_List'].apply(lambda x: repeat_unit_length(x, lengths))
    df["Linear_Abs_Dipole_Density"] = df['Monomer_List'].apply(lambda x: linear_absolute_dipole_density(x, dipoles, lengths))
    df["Max_HOMO"] = df['Monomer_List'].apply(lambda x: max_homo(x, homo))
    df["Hole_Tunneling_Barrier"] = df['Monomer_List'].apply(lambda x: hole_tunneling_barrier(x, homo))
    df["Through_Bond_Coupling"] = df['Monomer_List'].apply(lambda x: through_bond_coupling(x, transmissions))

    df = planarity_persistence_length(DATA_DIR / "LPP_all_combinations.txt", df)
    df.to_csv(DATA_DIR / "cleaned_data_for_prediction.csv", index=False)


if __name__ == "__main__":
    main()

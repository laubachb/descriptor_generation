#!/usr/bin/env python3
"""
ACSF (Atom-Centered Symmetry Functions) Descriptor Generation Example

This script demonstrates how to generate ACSF (also known as Behler-Parrinello)
descriptors using the DScribe library. ACSF descriptors encode the local chemical
environment around each atom using radial and angular symmetry functions.
"""

from __future__ import annotations
from monty.serialization import loadfn, dumpfn
from dscribe.descriptors import ACSF
from ase import Atoms
import numpy as np
from sklearn.preprocessing import StandardScaler
import os


def pymatgen_to_ase(structure):
    """
    Convert pymatgen Structure to ASE Atoms object.

    Args:
        structure: pymatgen Structure object

    Returns:
        ASE Atoms object with periodic boundary conditions
    """
    symbols = [site.species_string for site in structure]
    positions = structure.cart_coords
    cell = structure.lattice.matrix
    return Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)


def aggregate_atomic_descriptors(atomic_descriptors, method='mean_std'):
    """
    Aggregate atomic descriptors to create structure-level representation.

    Args:
        atomic_descriptors: 2D numpy array of atomic descriptors (n_atoms, n_features)
        method: Aggregation method - 'mean', 'mean_std', 'sum', 'bag_of_atoms'

    Returns:
        1D numpy array representing the entire structure
    """
    if method == 'mean':
        return np.mean(atomic_descriptors, axis=0)

    elif method == 'mean_std':
        # Concatenate mean and standard deviation
        mean_desc = np.mean(atomic_descriptors, axis=0)
        std_desc = np.std(atomic_descriptors, axis=0)
        return np.concatenate([mean_desc, std_desc])

    elif method == 'sum':
        return np.sum(atomic_descriptors, axis=0)

    elif method == 'bag_of_atoms':
        # Use percentile statistics for permutation invariance
        sorted_descriptors = np.sort(atomic_descriptors, axis=0)
        percentiles = [10, 25, 50, 75, 90]
        features = []
        for p in percentiles:
            features.extend(np.percentile(sorted_descriptors, p, axis=0))
        return np.array(features)

    else:
        raise ValueError(f"Unknown aggregation method: {method}")


def generate_acsf_descriptors(structures, acsf_params=None, aggregation_method='mean_std'):
    """
    Generate ACSF descriptors for a list of structures.

    Args:
        structures: List of pymatgen Structure objects
        acsf_params: Dictionary of ACSF parameters (optional)
        aggregation_method: Method for aggregating atomic descriptors

    Returns:
        descriptors: 2D numpy array of structure-level descriptors
        acsf_calculator: The ACSF descriptor object used
    """

    # Default ACSF parameters
    if acsf_params is None:
        acsf_params = {
            'species': ["Si"],
            'r_cut': 6.0,      # Cutoff radius in Angstroms
            'g2_params': [     # Radial symmetry functions (G2)
                [1, 1],        # [eta, Rs] - controls width and shift
                [1, 2],
                [1, 3],
            ],
            'g4_params': [     # Angular symmetry functions (G4)
                [1, 1, 1],     # [eta, zeta, lambda]
                [1, 2, 1],     # lambda = 1: peaks at 0°
                [1, 1, -1],    # lambda = -1: peaks at 180°
                [1, 2, -1],
            ],
            'periodic': True   # Use periodic boundary conditions
        }

    print(f"Initializing ACSF descriptor with parameters:")
    print(f"  species: {acsf_params['species']}")
    print(f"  r_cut: {acsf_params['r_cut']}")
    print(f"  g2_params (radial): {len(acsf_params['g2_params'])} functions")
    print(f"  g4_params (angular): {len(acsf_params['g4_params'])} functions")

    # Initialize ACSF descriptor
    acsf = ACSF(**acsf_params)

    # Convert structures to ASE format
    print(f"\nConverting {len(structures)} structures to ASE format...")
    ase_structures = [pymatgen_to_ase(struct) for struct in structures]

    # Calculate descriptors
    print(f"Generating ACSF descriptors with '{aggregation_method}' aggregation...")
    structure_descriptors = []

    for i, ase_structure in enumerate(ase_structures):
        if (i + 1) % 100 == 0 or i == 0:
            print(f"  Processing structure {i+1}/{len(ase_structures)}")

        # Get atomic descriptors for this structure
        atomic_descriptors = acsf.create(ase_structure)

        # Aggregate to structure level
        structure_descriptor = aggregate_atomic_descriptors(
            atomic_descriptors,
            method=aggregation_method
        )
        structure_descriptors.append(structure_descriptor)

    descriptors = np.array(structure_descriptors)
    print(f"\nGenerated descriptors with shape: {descriptors.shape}")
    print(f"  (n_structures={descriptors.shape[0]}, n_features={descriptors.shape[1]})")

    return descriptors, acsf


def main():
    """
    Demonstrate ACSF descriptor generation on a dataset.
    """
    print("="*70)
    print("ACSF (Behler-Parrinello) Descriptor Generation Example")
    print("="*70)

    # Load structures from JSON file
    data_file = "data.json"
    print(f"\nLoading structures from: {data_file}")

    if not os.path.exists(data_file):
        print(f"Error: Data file not found at {data_file}")
        print("Please update the data_file path to point to your structure data.")
        return

    data = loadfn(data_file)
    structures = [d["structure"] for d in data]
    print(f"Loaded {len(structures)} structures")

    # Define ACSF parameters
    # These can be tuned based on your system and required accuracy
    acsf_params = {
        'species': ["Si"],
        'r_cut': 6.0,
        'g2_params': [
            [0.5, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [4.0, 0.0],
        ],
        'g4_params': [
            [0.5, 1, 1],
            [0.5, 2, 1],
            [0.5, 1, -1],
            [0.5, 2, -1],
            [1.0, 1, 1],
            [1.0, 2, 1],
            [1.0, 1, -1],
            [1.0, 2, -1],
        ],
        'periodic': True
    }

    # Generate descriptors with different aggregation methods
    for aggregation in ['mean', 'mean_std', 'bag_of_atoms']:
        print(f"\n{'-'*70}")
        print(f"Aggregation method: {aggregation}")
        print(f"{'-'*70}")

        descriptors, acsf = generate_acsf_descriptors(
            structures,
            acsf_params=acsf_params,
            aggregation_method=aggregation
        )

        # Standardize descriptors
        scaler = StandardScaler()
        descriptors_scaled = scaler.fit_transform(descriptors)

        # Save descriptors
        output_dir = "acsf_descriptors"
        os.makedirs(output_dir, exist_ok=True)

        output_file = f"{output_dir}/acsf_descriptors_{aggregation}.npz"
        np.savez_compressed(
            output_file,
            descriptors=descriptors,
            descriptors_scaled=descriptors_scaled,
            aggregation_method=aggregation,
            acsf_params=acsf_params
        )
        print(f"\nSaved descriptors to: {output_file}")

        # Print statistics
        print(f"\nDescriptor statistics:")
        print(f"  Mean: {np.mean(descriptors_scaled):.6f}")
        print(f"  Std:  {np.std(descriptors_scaled):.6f}")
        print(f"  Min:  {np.min(descriptors_scaled):.6f}")
        print(f"  Max:  {np.max(descriptors_scaled):.6f}")

    print(f"\n{'='*70}")
    print("ACSF descriptor generation complete!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

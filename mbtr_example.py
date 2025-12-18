#!/usr/bin/env python3
"""
MBTR (Many-Body Tensor Representation) Descriptor Generation Example

This script demonstrates how to generate MBTR descriptors using the DScribe library.
MBTR is a many-body descriptor that encodes k-body correlations in the structure
through a distribution of geometric properties (distances, angles, dihedral angles).
"""

from __future__ import annotations
from monty.serialization import loadfn, dumpfn
from dscribe.descriptors import MBTR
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


def generate_mbtr_descriptors(structures, mbtr_params=None):
    """
    Generate MBTR descriptors for a list of structures.

    MBTR produces structure-level descriptors directly (no aggregation needed).

    Args:
        structures: List of pymatgen Structure objects
        mbtr_params: Dictionary of MBTR parameters (optional)

    Returns:
        descriptors: 2D numpy array of structure-level descriptors
        mbtr_calculator: The MBTR descriptor object used
    """

    # Default MBTR parameters
    if mbtr_params is None:
        mbtr_params = {
            'species': ["Si"],
            'periodic': True,
            'k2': {  # 2-body terms (interatomic distances)
                'geometry': {"function": "inverse_distance"},
                'grid': {"min": 0, "max": 1, "n": 100, "sigma": 0.1},
                'weighting': {"function": "exp", "scale": 0.5, "threshold": 1e-3}
            },
            'k3': {  # 3-body terms (bond angles)
                'geometry': {"function": "cosine"},
                'grid': {"min": -1, "max": 1, "n": 100, "sigma": 0.1},
                'weighting': {"function": "exp", "scale": 0.5, "threshold": 1e-3}
            },
            'normalization': 'l2'  # Normalize each descriptor
        }

    print(f"Initializing MBTR descriptor with parameters:")
    print(f"  species: {mbtr_params['species']}")
    print(f"  periodic: {mbtr_params['periodic']}")
    print(f"  k2 (distances): {mbtr_params['k2']['grid']['n']} grid points")
    print(f"  k3 (angles): {mbtr_params['k3']['grid']['n']} grid points")

    # Initialize MBTR descriptor
    mbtr = MBTR(**mbtr_params)

    # Convert structures to ASE format
    print(f"\nConverting {len(structures)} structures to ASE format...")
    ase_structures = [pymatgen_to_ase(struct) for struct in structures]

    # Calculate descriptors
    print(f"Generating MBTR descriptors...")
    structure_descriptors = []

    for i, ase_structure in enumerate(ase_structures):
        if (i + 1) % 100 == 0 or i == 0:
            print(f"  Processing structure {i+1}/{len(ase_structures)}")

        # Get structure-level descriptor (MBTR outputs one descriptor per structure)
        descriptor = mbtr.create(ase_structure)
        structure_descriptors.append(descriptor)

    descriptors = np.array(structure_descriptors)
    print(f"\nGenerated descriptors with shape: {descriptors.shape}")
    print(f"  (n_structures={descriptors.shape[0]}, n_features={descriptors.shape[1]})")

    return descriptors, mbtr


def main():
    """
    Demonstrate MBTR descriptor generation on a dataset.
    """
    print("="*70)
    print("MBTR (Many-Body Tensor Representation) Descriptor Generation Example")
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

    # Example 1: 2-body + 3-body MBTR
    print(f"\n{'-'*70}")
    print(f"Configuration 1: 2-body (distances) + 3-body (angles)")
    print(f"{'-'*70}")

    mbtr_params_2_3 = {
        'species': ["Si"],
        'periodic': True,
        'k2': {
            'geometry': {"function": "inverse_distance"},
            'grid': {"min": 0, "max": 1, "n": 100, "sigma": 0.1},
            'weighting': {"function": "exp", "scale": 0.5, "threshold": 1e-3}
        },
        'k3': {
            'geometry': {"function": "cosine"},
            'grid': {"min": -1, "max": 1, "n": 100, "sigma": 0.1},
            'weighting': {"function": "exp", "scale": 0.5, "threshold": 1e-3}
        },
        'normalization': 'l2'
    }

    descriptors, mbtr = generate_mbtr_descriptors(
        structures,
        mbtr_params=mbtr_params_2_3
    )

    # Standardize descriptors
    scaler = StandardScaler()
    descriptors_scaled = scaler.fit_transform(descriptors)

    # Save descriptors
    output_dir = "mbtr_descriptors"
    os.makedirs(output_dir, exist_ok=True)

    output_file = f"{output_dir}/mbtr_descriptors_k2_k3.npz"
    np.savez_compressed(
        output_file,
        descriptors=descriptors,
        descriptors_scaled=descriptors_scaled,
        mbtr_params=mbtr_params_2_3
    )
    print(f"\nSaved descriptors to: {output_file}")

    # Print statistics
    print(f"\nDescriptor statistics:")
    print(f"  Mean: {np.mean(descriptors_scaled):.6f}")
    print(f"  Std:  {np.std(descriptors_scaled):.6f}")
    print(f"  Min:  {np.min(descriptors_scaled):.6f}")
    print(f"  Max:  {np.max(descriptors_scaled):.6f}")

    # Example 2: 2-body only (faster, good for initial exploration)
    print(f"\n{'-'*70}")
    print(f"Configuration 2: 2-body (distances) only")
    print(f"{'-'*70}")

    mbtr_params_2 = {
        'species': ["Si"],
        'periodic': True,
        'k2': {
            'geometry': {"function": "inverse_distance"},
            'grid': {"min": 0, "max": 1, "n": 150, "sigma": 0.1},
            'weighting': {"function": "exp", "scale": 0.5, "threshold": 1e-3}
        },
        'normalization': 'l2'
    }

    descriptors_2, mbtr_2 = generate_mbtr_descriptors(
        structures,
        mbtr_params=mbtr_params_2
    )

    scaler_2 = StandardScaler()
    descriptors_2_scaled = scaler_2.fit_transform(descriptors_2)

    output_file_2 = f"{output_dir}/mbtr_descriptors_k2_only.npz"
    np.savez_compressed(
        output_file_2,
        descriptors=descriptors_2,
        descriptors_scaled=descriptors_2_scaled,
        mbtr_params=mbtr_params_2
    )
    print(f"\nSaved descriptors to: {output_file_2}")

    print(f"\nDescriptor statistics:")
    print(f"  Mean: {np.mean(descriptors_2_scaled):.6f}")
    print(f"  Std:  {np.std(descriptors_2_scaled):.6f}")
    print(f"  Min:  {np.min(descriptors_2_scaled):.6f}")
    print(f"  Max:  {np.max(descriptors_2_scaled):.6f}")

    print(f"\n{'='*70}")
    print("MBTR descriptor generation complete!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

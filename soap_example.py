#!/usr/bin/env python3
"""
SOAP (Smooth Overlap of Atomic Positions) Descriptor Generation Example

This script demonstrates how to generate SOAP descriptors using the DScribe library.
SOAP descriptors capture the local atomic environment around each atom and are
rotation, translation, and permutation invariant.
"""

from __future__ import annotations
from monty.serialization import loadfn, dumpfn
from dscribe.descriptors import SOAP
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


def generate_soap_descriptors(structures, soap_params=None, aggregation_method='mean_std'):
    """
    Generate SOAP descriptors for a list of structures.

    Args:
        structures: List of pymatgen Structure objects
        soap_params: Dictionary of SOAP parameters (optional)
        aggregation_method: Method for aggregating atomic descriptors

    Returns:
        descriptors: 2D numpy array of structure-level descriptors
        soap_calculator: The SOAP descriptor object used
    """

    # Default SOAP parameters
    if soap_params is None:
        soap_params = {
            'species': ["Si"],  # Chemical species in the dataset
            'periodic': True,   # Use periodic boundary conditions
            'r_cut': 5.0,      # Cutoff radius in Angstroms
            'n_max': 8,        # Number of radial basis functions
            'l_max': 8,        # Maximum degree of spherical harmonics
            'average': "off",   # Don't average over atoms (we'll do custom aggregation)
            'sparse': False    # Return dense arrays
        }

    print(f"Initializing SOAP descriptor with parameters:")
    for key, value in soap_params.items():
        print(f"  {key}: {value}")

    # Initialize SOAP descriptor
    soap = SOAP(**soap_params)

    # Convert structures to ASE format
    print(f"\nConverting {len(structures)} structures to ASE format...")
    ase_structures = [pymatgen_to_ase(struct) for struct in structures]

    # Calculate descriptors
    print(f"Generating SOAP descriptors with '{aggregation_method}' aggregation...")
    structure_descriptors = []

    for i, ase_structure in enumerate(ase_structures):
        if (i + 1) % 100 == 0 or i == 0:
            print(f"  Processing structure {i+1}/{len(ase_structures)}")

        # Get atomic descriptors for this structure
        atomic_descriptors = soap.create(ase_structure)

        # Aggregate to structure level
        structure_descriptor = aggregate_atomic_descriptors(
            atomic_descriptors,
            method=aggregation_method
        )
        structure_descriptors.append(structure_descriptor)

    descriptors = np.array(structure_descriptors)
    print(f"\nGenerated descriptors with shape: {descriptors.shape}")
    print(f"  (n_structures={descriptors.shape[0]}, n_features={descriptors.shape[1]})")

    return descriptors, soap


def main():
    """
    Demonstrate SOAP descriptor generation on a dataset.
    """
    print("="*70)
    print("SOAP Descriptor Generation Example")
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

    # Define SOAP parameters
    soap_params = {
        'species': ["Si"],
        'periodic': True,
        'r_cut': 5.0,
        'n_max': 8,
        'l_max': 8,
        'average': "off",
        'sparse': False
    }

    # Generate descriptors with different aggregation methods
    for aggregation in ['mean', 'mean_std', 'bag_of_atoms']:
        print(f"\n{'-'*70}")
        print(f"Aggregation method: {aggregation}")
        print(f"{'-'*70}")

        descriptors, soap = generate_soap_descriptors(
            structures,
            soap_params=soap_params,
            aggregation_method=aggregation
        )

        # Standardize descriptors
        scaler = StandardScaler()
        descriptors_scaled = scaler.fit_transform(descriptors)

        # Save descriptors
        output_dir = "soap_descriptors"
        os.makedirs(output_dir, exist_ok=True)

        output_file = f"{output_dir}/soap_descriptors_{aggregation}.npz"
        np.savez_compressed(
            output_file,
            descriptors=descriptors,
            descriptors_scaled=descriptors_scaled,
            aggregation_method=aggregation,
            soap_params=soap_params
        )
        print(f"\nSaved descriptors to: {output_file}")

        # Print statistics
        print(f"\nDescriptor statistics:")
        print(f"  Mean: {np.mean(descriptors_scaled):.6f}")
        print(f"  Std:  {np.std(descriptors_scaled):.6f}")
        print(f"  Min:  {np.min(descriptors_scaled):.6f}")
        print(f"  Max:  {np.max(descriptors_scaled):.6f}")

    print(f"\n{'='*70}")
    print("SOAP descriptor generation complete!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

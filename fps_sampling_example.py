#!/usr/bin/env python3
"""
Farthest Point Sampling (FPS) Example for Structure Selection

This script demonstrates how to use Farthest Point Sampling to select a diverse
subset of structures from a dataset. FPS iteratively selects points that are
maximally distant from already selected points, ensuring good coverage of the
descriptor space.
"""

from __future__ import annotations
from monty.serialization import loadfn, dumpfn
from dscribe.descriptors import SOAP
from ase import Atoms
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from skmatter.sample_selection import FPS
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
        mean_desc = np.mean(atomic_descriptors, axis=0)
        std_desc = np.std(atomic_descriptors, axis=0)
        return np.concatenate([mean_desc, std_desc])

    elif method == 'sum':
        return np.sum(atomic_descriptors, axis=0)

    elif method == 'bag_of_atoms':
        sorted_descriptors = np.sort(atomic_descriptors, axis=0)
        percentiles = [10, 25, 50, 75, 90]
        features = []
        for p in percentiles:
            features.extend(np.percentile(sorted_descriptors, p, axis=0))
        return np.array(features)

    else:
        raise ValueError(f"Unknown aggregation method: {method}")


def generate_structure_descriptors(structures, soap_params=None, aggregation_method='mean_std'):
    """
    Generate structure-level SOAP descriptors.

    Args:
        structures: List of pymatgen Structure objects
        soap_params: Dictionary of SOAP parameters
        aggregation_method: Method for aggregating atomic descriptors

    Returns:
        2D numpy array of structure descriptors
    """
    if soap_params is None:
        soap_params = {
            'species': ["Si"],
            'periodic': True,
            'r_cut': 5.0,
            'n_max': 8,
            'l_max': 8,
            'average': "off",
            'sparse': False
        }

    print(f"Generating SOAP descriptors with '{aggregation_method}' aggregation...")
    soap = SOAP(**soap_params)
    ase_structures = [pymatgen_to_ase(struct) for struct in structures]

    structure_descriptors = []
    for i, ase_structure in enumerate(ase_structures):
        if (i + 1) % 100 == 0 or i == 0:
            print(f"  Processing structure {i+1}/{len(ase_structures)}")

        atomic_descriptors = soap.create(ase_structure)
        structure_descriptor = aggregate_atomic_descriptors(
            atomic_descriptors,
            method=aggregation_method
        )
        structure_descriptors.append(structure_descriptor)

    return np.array(structure_descriptors)


def fps_selection(data, descriptors, pruning_ratio, random_seed=None):
    """
    Select structures using Farthest Point Sampling.

    Args:
        data: List of structure dictionaries
        descriptors: 2D array of structure descriptors (standardized)
        pruning_ratio: Fraction of structures to keep (e.g., 0.1 = keep 10%)
        random_seed: Random seed for FPS initialization

    Returns:
        pruned_data: Selected subset of structures
        selected_indices: Indices of selected structures
        selection_info: Dictionary with selection statistics
    """
    n_select = max(1, int(len(data) * pruning_ratio))

    print(f"\nApplying FPS to select {n_select} structures ({pruning_ratio:.1%})...")

    # Initialize and run FPS
    if random_seed is not None:
        fps = FPS(n_to_select=n_select, random_state=random_seed)
        print(f"  Using random seed: {random_seed}")
    else:
        fps = FPS(n_to_select=n_select)

    fps.fit(descriptors)
    selected_indices = fps.selected_idx_

    # Create pruned dataset
    pruned_data = [data[i] for i in selected_indices]

    # Calculate diversity metrics
    all_distances = pairwise_distances(descriptors)
    selected_distances = pairwise_distances(descriptors[selected_indices])

    mean_dist_all = np.mean(all_distances[np.triu_indices_from(all_distances, k=1)])
    mean_dist_selected = np.mean(selected_distances[np.triu_indices_from(selected_distances, k=1)])

    selection_info = {
        'n_original': len(data),
        'n_selected': n_select,
        'pruning_ratio': pruning_ratio,
        'selected_indices': selected_indices.tolist(),
        'mean_distance_original': float(mean_dist_all),
        'mean_distance_selected': float(mean_dist_selected),
        'diversity_ratio': float(mean_dist_selected / mean_dist_all),
        'random_seed': random_seed
    }

    print(f"  Selected {n_select} structures")
    print(f"  Diversity ratio: {selection_info['diversity_ratio']:.3f}")
    print(f"    (>1.0 means selected subset is more diverse)")

    return pruned_data, selected_indices, selection_info


def main():
    """
    Demonstrate FPS-based structure selection.
    """
    print("="*70)
    print("Farthest Point Sampling (FPS) for Structure Selection")
    print("="*70)

    # Load structures
    data_file = "data.json"
    print(f"\nLoading structures from: {data_file}")

    if not os.path.exists(data_file):
        print(f"Error: Data file not found at {data_file}")
        print("Please update the data_file path to point to your structure data.")
        return

    data = loadfn(data_file)
    structures = [d["structure"] for d in data]
    print(f"Loaded {len(structures)} structures")

    # Generate structure descriptors
    print(f"\n{'-'*70}")
    print("Step 1: Generate Structure Descriptors")
    print(f"{'-'*70}")

    soap_params = {
        'species': ["Si"],
        'periodic': True,
        'r_cut': 5.0,
        'n_max': 8,
        'l_max': 8,
        'average': "off",
        'sparse': False
    }

    descriptors = generate_structure_descriptors(
        structures,
        soap_params=soap_params,
        aggregation_method='mean_std'
    )

    print(f"\nDescriptor shape: {descriptors.shape}")

    # Standardize descriptors
    scaler = StandardScaler()
    descriptors_scaled = scaler.fit_transform(descriptors)

    # Apply FPS at different pruning ratios
    print(f"\n{'-'*70}")
    print("Step 2: Apply Farthest Point Sampling")
    print(f"{'-'*70}")

    pruning_ratios = [0.1, 0.2, 0.3, 0.5]
    random_seed = 42

    output_dir = "fps_selected"
    os.makedirs(output_dir, exist_ok=True)

    for ratio in pruning_ratios:
        print(f"\n{'='*70}")
        print(f"Pruning ratio: {ratio:.1%}")
        print(f"{'='*70}")

        pruned_data, selected_indices, selection_info = fps_selection(
            data,
            descriptors_scaled,
            pruning_ratio=ratio,
            random_seed=random_seed
        )

        # Save results
        percentage = int(ratio * 100)
        data_filename = f"{output_dir}/selected_structures_{percentage}percent.json"
        info_filename = f"{output_dir}/selected_structures_{percentage}percent_info.json"

        dumpfn(pruned_data, data_filename, indent=2)
        dumpfn(selection_info, info_filename, indent=2)

        print(f"\n  Saved structures to: {data_filename}")
        print(f"  Saved metadata to: {info_filename}")

    # Optional: Multiple replicates with different random seeds
    print(f"\n{'-'*70}")
    print("Step 3: Multiple Replicates (10% selection)")
    print(f"{'-'*70}")

    n_replicates = 3
    replicate_seeds = [42, 123, 456]
    ratio = 0.1

    replicate_dir = f"{output_dir}/replicates"
    os.makedirs(replicate_dir, exist_ok=True)

    for rep_idx, seed in enumerate(replicate_seeds, start=1):
        print(f"\nReplicate {rep_idx} (seed={seed}):")

        pruned_data, selected_indices, selection_info = fps_selection(
            data,
            descriptors_scaled,
            pruning_ratio=ratio,
            random_seed=seed
        )

        data_filename = f"{replicate_dir}/selected_10percent_replicate{rep_idx}.json"
        info_filename = f"{replicate_dir}/selected_10percent_replicate{rep_idx}_info.json"

        dumpfn(pruned_data, data_filename, indent=2)
        dumpfn(selection_info, info_filename, indent=2)

        print(f"  Saved to: {data_filename}")

    print(f"\n{'='*70}")
    print("FPS sampling complete!")
    print(f"Results saved in: {output_dir}/")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

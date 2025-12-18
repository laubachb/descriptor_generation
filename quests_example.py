#!/usr/bin/env python3
"""
QUESTS (Quick Uncertainty and Entropy via STructural Similarity) Example

This script demonstrates how to use QUESTS descriptors for analyzing atomic
structures, computing information entropy, maximum entropy, and dataset diversity.

QUESTS provides a structural descriptor based on k-nearest neighbors that is
fast to compute, using only distances between atoms within an environment.
It enables uncertainty quantification and entropy estimation without requiring
a trained model.
"""

from __future__ import annotations
from monty.serialization import loadfn, dumpfn
from ase import Atoms
import numpy as np
import os

try:
    from quests.descriptor import get_descriptors
    from quests.entropy import entropy, diversity
    QUESTS_AVAILABLE = True
except ImportError:
    QUESTS_AVAILABLE = False
    print("Warning: QUESTS not installed. Install with: pip install quests")
    print("Or from source: git clone https://github.com/dskoda/quests && cd quests && pip install .")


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


def generate_quests_descriptors(structures, n_neighbors=32, cutoff=5.0):
    """
    Generate QUESTS descriptors for a list of structures.

    Args:
        structures: List of pymatgen Structure objects
        n_neighbors: Number of nearest neighbors to consider (default: 32)
        cutoff: Cutoff distance in Angstroms (default: 5.0)

    Returns:
        descriptors: 2D numpy array of QUESTS descriptors (n_structures, n_features)
    """
    if not QUESTS_AVAILABLE:
        raise ImportError("QUESTS package is required. Install with: pip install quests")

    print(f"\nGenerating QUESTS descriptors:")
    print(f"  n_neighbors (k): {n_neighbors}")
    print(f"  cutoff: {cutoff} Å")

    # Convert structures to ASE format
    print(f"\nConverting {len(structures)} structures to ASE format...")
    ase_structures = [pymatgen_to_ase(struct) for struct in structures]

    # Calculate descriptors using QUESTS
    print(f"Computing QUESTS descriptors...")
    descriptors = get_descriptors(ase_structures, k=n_neighbors, cutoff=cutoff)

    print(f"\nGenerated QUESTS descriptors:")
    print(f"  Shape: {descriptors.shape}")
    print(f"  (n_structures={descriptors.shape[0]}, n_features={descriptors.shape[1]})")

    return descriptors


def compute_information_entropy(descriptors, bandwidth=0.015, batch_size=10000):
    """
    Compute information entropy using QUESTS descriptors.

    The information entropy measures the diversity of the dataset.
    Higher entropy indicates more diverse structures.

    Args:
        descriptors: 2D numpy array of QUESTS descriptors
        bandwidth: Bandwidth for Gaussian kernel (default: 0.015 1/Å)
        batch_size: Batch size for computation (default: 10000)

    Returns:
        entropy_value: Information entropy value
    """
    if not QUESTS_AVAILABLE:
        raise ImportError("QUESTS package is required")

    print(f"\n{'='*70}")
    print(f"Computing Information Entropy")
    print(f"{'='*70}")
    print(f"Bandwidth (h): {bandwidth} 1/Å")
    print(f"Batch size: {batch_size}")

    # Compute entropy using QUESTS
    entropy_value = entropy(descriptors, h=bandwidth, batch_size=batch_size)

    print(f"\nInformation Entropy: {entropy_value:.4f} nats")

    return entropy_value


def compute_maximum_entropy(n_structures):
    """
    Compute maximum possible entropy for a dataset.

    Maximum entropy occurs when all structures are equally likely,
    i.e., uniform distribution: H_max = log(N)

    Args:
        n_structures: Number of structures in dataset

    Returns:
        max_entropy: Maximum entropy value
    """
    max_entropy = np.log(n_structures)

    print(f"\n{'='*70}")
    print(f"Maximum Entropy")
    print(f"{'='*70}")
    print(f"Number of structures: {n_structures}")
    print(f"Maximum entropy: {max_entropy:.4f} nats")
    print(f"  (Achieved with uniform distribution)")

    return max_entropy


def compute_diversity_metrics(descriptors, bandwidth=0.015, batch_size=10000):
    """
    Compute diversity metrics for the dataset.

    Args:
        descriptors: 2D numpy array of QUESTS descriptors
        bandwidth: Bandwidth for Gaussian kernel
        batch_size: Batch size for computation

    Returns:
        diversity_dict: Dictionary with diversity metrics
    """
    if not QUESTS_AVAILABLE:
        raise ImportError("QUESTS package is required")

    print(f"\n{'='*70}")
    print(f"Computing Diversity Metrics")
    print(f"{'='*70}")

    # Compute diversity using QUESTS
    diversity_value = diversity(descriptors, h=bandwidth, batch_size=batch_size)

    # Compute pairwise distances for additional metrics
    from scipy.spatial.distance import pdist, squareform
    distances = squareform(pdist(descriptors))

    # Mean pairwise distance (simple diversity measure)
    mean_distance = np.mean(distances[np.triu_indices_from(distances, k=1)])

    # Std of pairwise distances
    std_distance = np.std(distances[np.triu_indices_from(distances, k=1)])

    diversity_dict = {
        'diversity': float(diversity_value),
        'mean_pairwise_distance': float(mean_distance),
        'std_pairwise_distance': float(std_distance),
        'nominal_dataset_size': len(descriptors),
    }

    print(f"\nDiversity Metrics:")
    print(f"  QUESTS Diversity: {diversity_value:.4f}")
    print(f"  Mean pairwise distance: {mean_distance:.4f}")
    print(f"  Std pairwise distance: {std_distance:.4f}")
    print(f"  Nominal dataset size: {len(descriptors)}")

    return diversity_dict


def compute_information_gap(descriptors_train, descriptors_test, bandwidth=0.015):
    """
    Compute information gap between training and test sets.

    The information gap measures how well the training set covers
    the test set in descriptor space.

    Args:
        descriptors_train: List of training QUESTS descriptors
        descriptors_test: List of test QUESTS descriptors
        bandwidth: Bandwidth for Gaussian kernel

    Returns:
        info_gap: Information gap value
    """
    print(f"\n{'='*70}")
    print(f"Computing Information Gap")
    print(f"{'='*70}")

    train_array = np.vstack(descriptors_train)
    test_array = np.vstack(descriptors_test)

    # Compute cross-distances (test to train)
    from scipy.spatial.distance import cdist
    cross_distances = cdist(test_array, train_array)

    # For each test point, find minimum distance to training set
    min_distances = np.min(cross_distances, axis=1)

    # Information gap (mean minimum distance)
    info_gap = np.mean(min_distances)

    print(f"\nInformation Gap Results:")
    print(f"  Training set size: {len(descriptors_train)}")
    print(f"  Test set size: {len(descriptors_test)}")
    print(f"  Information gap: {info_gap:.4f}")
    print(f"  Mean min distance: {info_gap:.4f}")
    print(f"  Std min distance: {np.std(min_distances):.4f}")

    return info_gap


def main():
    """
    Demonstrate QUESTS descriptor generation and entropy analysis.
    """
    print("="*70)
    print("QUESTS Descriptor Generation and Entropy Analysis")
    print("="*70)

    if not QUESTS_AVAILABLE:
        print("\nQUESTS package not available.")
        print("\nInstallation instructions:")
        print("  pip install quests")
        print("\nOr from source:")
        print("  git clone https://github.com/dskoda/quests")
        print("  cd quests")
        print("  pip install .")
        return

    # Load structures
    data_file = "data.json"
    print(f"\nLoading structures from: {data_file}")

    if not os.path.exists(data_file):
        print(f"Error: Data file not found at {data_file}")
        return

    data = loadfn(data_file)
    structures = [d["structure"] for d in data]
    print(f"Loaded {len(structures)} structures")

    # QUESTS parameters (typical values from literature)
    n_neighbors = 32
    cutoff = 5.0
    bandwidth = 0.015  # 1/Å

    # Generate QUESTS descriptors
    print(f"\n{'-'*70}")
    print("Step 1: Generate QUESTS Descriptors")
    print(f"{'-'*70}")

    descriptors = generate_quests_descriptors(
        structures,
        n_neighbors=n_neighbors,
        cutoff=cutoff
    )

    # Compute information entropy
    print(f"\n{'-'*70}")
    print("Step 2: Compute Information Entropy")
    print(f"{'-'*70}")

    entropy_value = compute_information_entropy(
        descriptors,
        bandwidth=bandwidth
    )

    # Compute maximum entropy
    print(f"\n{'-'*70}")
    print("Step 3: Compute Maximum Entropy")
    print(f"{'-'*70}")

    max_entropy = compute_maximum_entropy(len(structures))

    # Compute normalized entropy
    normalized_entropy = entropy_value / max_entropy
    print(f"\nNormalized Entropy: {normalized_entropy:.4f}")
    print(f"  (Ratio of actual to maximum entropy)")

    # Compute diversity metrics
    print(f"\n{'-'*70}")
    print("Step 4: Compute Diversity Metrics")
    print(f"{'-'*70}")

    diversity_metrics = compute_diversity_metrics(
        descriptors,
        bandwidth=bandwidth
    )

    # Optional: Compute information gap (split dataset)
    info_gap = None
    if len(structures) >= 20:
        print(f"\n{'-'*70}")
        print("Step 5: Compute Information Gap (Train/Test Split)")
        print(f"{'-'*70}")

        # Simple 80/20 split
        split_idx = int(0.8 * len(descriptors))
        descriptors_train = descriptors[:split_idx]
        descriptors_test = descriptors[split_idx:]

        info_gap = compute_information_gap(
            descriptors_train,
            descriptors_test,
            bandwidth=bandwidth
        )

    # Save results
    output_dir = "quests_results"
    os.makedirs(output_dir, exist_ok=True)

    # Save descriptors
    np.savez_compressed(
        f"{output_dir}/quests_descriptors.npz",
        descriptors=descriptors,
        n_neighbors=n_neighbors,
        cutoff=cutoff
    )
    print(f"\n✓ Saved descriptors to: {output_dir}/quests_descriptors.npz")

    # Save entropy and diversity metrics
    results = {
        'information_entropy': float(entropy_value),
        'maximum_entropy': float(max_entropy),
        'normalized_entropy': float(normalized_entropy),
        'diversity_metrics': diversity_metrics,
        'parameters': {
            'n_neighbors': n_neighbors,
            'cutoff': cutoff,
            'bandwidth': bandwidth
        }
    }

    if info_gap is not None:
        results['information_gap'] = float(info_gap)

    dumpfn(results, f"{output_dir}/quests_analysis.json", indent=2)
    print(f"✓ Saved analysis to: {output_dir}/quests_analysis.json")

    # Summary
    print(f"\n{'='*70}")
    print("Summary")
    print(f"{'='*70}")
    print(f"Dataset size: {len(structures)} structures")
    print(f"Information entropy: {entropy_value:.4f} nats")
    print(f"Maximum entropy: {max_entropy:.4f} nats")
    print(f"Normalized entropy: {normalized_entropy:.4f}")
    print(f"QUESTS Diversity: {diversity_metrics['diversity']:.4f}")
    print(f"\nInterpretation:")
    print(f"  - Higher entropy → More diverse dataset")
    print(f"  - Normalized entropy closer to 1.0 → Maximum diversity")
    print(f"  - Higher diversity value → Greater structural variation")

    print(f"\n{'='*70}")
    print("QUESTS analysis complete!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

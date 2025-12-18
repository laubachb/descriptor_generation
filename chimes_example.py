#!/usr/bin/env python3
"""
ChIMES (Chebyshev Interaction Model for Efficient Simulation) Descriptor Processing

This script demonstrates how to process atomic descriptors from ChIMES calculations.
ChIMES generates atomic descriptors (the "A matrix") that can be aggregated to
structure-level representations for machine learning applications.

Key features:
- Read atomic descriptors from ChIMES output (A.txt format)
- Parse frame-by-frame descriptor matrices
- Aggregate to structure-level descriptors
- Handle multi-frame trajectory data
- Detect and handle NaN values

ChIMES descriptors:
- Generated from Chebyshev polynomial basis functions
- Encode n-body interactions (2-body, 3-body, 4-body)
- Atomic-level descriptors that can be aggregated
- Computationally efficient for MD simulations

References:
- ChIMES: https://chimes-calculator.readthedocs.io/
- Lindsey & Fried, J. Chem. Theory Comput. 2017, 13, 6222-6229
- https://doi.org/10.1021/acs.jctc.7b00867
"""

from __future__ import annotations
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
import os


def read_chimes_descriptors(a_path='A.txt', natoms_path='natoms.txt'):
    """
    Read atomic descriptors from ChIMES output files.

    ChIMES generates an "A matrix" containing atomic descriptors for each frame.
    The format is:
    - Each frame has 3*natoms descriptor rows
    - Followed by 3 metadata lines
    - Descriptors are space-separated floating point numbers

    Args:
        a_path: Path to A.txt file (atomic descriptors)
        natoms_path: Path to natoms.txt file (number of atoms per frame)

    Returns:
        descriptor_dict: Dictionary mapping frame_index -> descriptor_matrix (natoms*3, n_features)
        metadata: Dictionary with parsing information
    """
    print(f"Reading ChIMES descriptors from: {a_path}")
    print(f"Reading atom counts from: {natoms_path}")

    # Read input files
    with open(a_path, 'r') as f:
        a_lines = f.readlines()

    with open(natoms_path, 'r') as f:
        natoms_lines = f.readlines()

    # Parse number of atoms per frame
    natoms_list = [int(line.strip()) for line in natoms_lines]
    print(f"\nTotal frames in natoms.txt: {len(natoms_list)}")

    descriptor_dict = {}
    frames_with_nan = []
    frames_with_errors = []

    index = 0
    frame = 0

    while index < len(a_lines) and frame < len(natoms_list):
        try:
            natoms = natoms_list[frame]
        except IndexError:
            print(f"Warning: Frame {frame} out of range in natoms_list")
            break

        # Each frame block:
        # - 3 * natoms lines of atomic descriptors
        # - 3 lines of metadata
        chunk_size = 3 * natoms + 3

        if index + chunk_size > len(a_lines):
            print(f"Warning: Incomplete data for frame {frame}. Stopping.")
            break

        # Extract atomic descriptor lines (skip last 3 metadata lines)
        descriptor_lines = a_lines[index : index + 3 * natoms]

        try:
            # Parse descriptor matrix
            matrix = np.array([
                list(map(float, line.strip().split()))
                for line in descriptor_lines
            ])

            # Check for NaN values
            if np.isnan(matrix).any():
                nan_count = np.isnan(matrix).sum()
                frames_with_nan.append((frame, nan_count))
                print(f"  Warning: Frame {frame} contains {nan_count} NaN values")

            # Store descriptor matrix
            descriptor_dict[frame] = matrix

            if frame % 100 == 0 or frame == 0:
                print(f"  Processed frame {frame}: {matrix.shape[0]} atoms, {matrix.shape[1]} features")

        except ValueError as e:
            frames_with_errors.append((frame, str(e)))
            print(f"  Error parsing frame {frame} at line {index}: {e}")

        # Move to next frame
        index += chunk_size
        frame += 1

    # Summary
    print(f"\n{'='*70}")
    print(f"Processing complete:")
    print(f"  Successfully parsed: {len(descriptor_dict)} frames")
    print(f"  Frames with NaN: {len(frames_with_nan)}")
    print(f"  Frames with errors: {len(frames_with_errors)}")
    print(f"{'='*70}")

    metadata = {
        'n_frames': len(descriptor_dict),
        'frames_with_nan': frames_with_nan,
        'frames_with_errors': frames_with_errors,
        'source_files': {
            'descriptors': a_path,
            'natoms': natoms_path
        }
    }

    return descriptor_dict, metadata


def aggregate_atomic_descriptors(descriptor_matrix, method='mean_std'):
    """
    Aggregate atomic descriptors to structure-level representation.

    Args:
        descriptor_matrix: 2D numpy array (n_atoms*3, n_features)
        method: Aggregation method - 'mean', 'mean_std', 'sum', 'bag_of_atoms'

    Returns:
        1D numpy array of structure-level descriptor
    """
    if method == 'mean':
        return np.mean(descriptor_matrix, axis=0)

    elif method == 'mean_std':
        mean_desc = np.mean(descriptor_matrix, axis=0)
        std_desc = np.std(descriptor_matrix, axis=0)
        return np.concatenate([mean_desc, std_desc])

    elif method == 'sum':
        return np.sum(descriptor_matrix, axis=0)

    elif method == 'bag_of_atoms':
        sorted_descriptors = np.sort(descriptor_matrix, axis=0)
        percentiles = [10, 25, 50, 75, 90]
        features = []
        for p in percentiles:
            features.extend(np.percentile(sorted_descriptors, p, axis=0))
        return np.array(features)

    else:
        raise ValueError(f"Unknown aggregation method: {method}")


def generate_structure_descriptors(descriptor_dict, aggregation_method='mean_std'):
    """
    Convert frame-level atomic descriptors to structure-level descriptors.

    Args:
        descriptor_dict: Dictionary from read_chimes_descriptors()
        aggregation_method: How to aggregate atomic descriptors

    Returns:
        frame_indices: List of frame indices
        structure_descriptors: 2D numpy array (n_frames, n_features)
        aggregation_info: Dictionary with statistics
    """
    print(f"\n{'='*70}")
    print(f"Aggregating atomic descriptors using '{aggregation_method}' method")
    print(f"{'='*70}")

    frame_indices = sorted(descriptor_dict.keys())
    structure_descriptors = []
    frames_with_zero_std = []

    for i, frame_idx in enumerate(frame_indices):
        matrix = descriptor_dict[frame_idx]

        # Aggregate to structure level
        struct_desc = aggregate_atomic_descriptors(matrix, method=aggregation_method)
        structure_descriptors.append(struct_desc)

        # Check for zero standard deviation components (if using mean_std)
        if aggregation_method == 'mean_std':
            n_features = matrix.shape[1]
            std_part = struct_desc[n_features:]  # Second half is std
            zero_std_count = np.sum(std_part == 0)
            if zero_std_count > 0:
                frames_with_zero_std.append((frame_idx, zero_std_count))

        if (i + 1) % 100 == 0 or i == 0:
            print(f"  Aggregated frame {frame_idx}: {struct_desc.shape[0]} features")

    structure_descriptors = np.array(structure_descriptors)

    print(f"\n{'='*70}")
    print(f"Structure-level descriptors generated:")
    print(f"  Shape: {structure_descriptors.shape}")
    print(f"  (n_structures={structure_descriptors.shape[0]}, n_features={structure_descriptors.shape[1]})")

    if frames_with_zero_std:
        print(f"\n  Warning: {len(frames_with_zero_std)} frames have components with zero std")
        print(f"  This may indicate uniform descriptor values (e.g., single-element systems)")

    print(f"{'='*70}")

    aggregation_info = {
        'method': aggregation_method,
        'n_structures': len(frame_indices),
        'n_features': structure_descriptors.shape[1],
        'frames_with_zero_std': frames_with_zero_std
    }

    return frame_indices, structure_descriptors, aggregation_info


def save_descriptors(frame_indices, descriptors, output_path, metadata=None):
    """
    Save structure-level descriptors to compressed numpy format.

    Args:
        frame_indices: List of frame indices
        descriptors: 2D numpy array of descriptors
        output_path: Path for output .npz file
        metadata: Optional dictionary with additional information
    """
    save_dict = {
        'frame_indices': np.array(frame_indices),
        'descriptors': descriptors,
    }

    if metadata is not None:
        save_dict['metadata'] = metadata

    np.savez_compressed(output_path, **save_dict)
    print(f"\nSaved descriptors to: {output_path}")


def main():
    """
    Demonstrate ChIMES descriptor processing workflow.
    """
    print("="*70)
    print("ChIMES Atomic Descriptor Processing")
    print("="*70)

    # Check if ChIMES output files exist
    # First try local directory, then fall back to ../chimes/
    if os.path.exists("A.txt") and os.path.exists("natoms.txt"):
        a_path = "A.txt"
        natoms_path = "natoms.txt"
    elif os.path.exists("../chimes/A.txt") and os.path.exists("../chimes/natoms.txt"):
        a_path = "../chimes/A.txt"
        natoms_path = "../chimes/natoms.txt"
    else:
        print(f"\nError: ChIMES output files not found")
        print(f"\nExpected files in one of these locations:")
        print(f"  - A.txt and natoms.txt (current directory)")
        print(f"  - ../chimes/A.txt and ../chimes/natoms.txt")
        print(f"\nPlease copy ChIMES output files to this directory or run ChIMES to generate them.")
        print(f"\nSee the ../chimes/ directory for examples with real data.")
        return

    # Step 1: Read atomic descriptors
    print(f"\n{'='*70}")
    print("Step 1: Read ChIMES Atomic Descriptors")
    print(f"{'='*70}")

    descriptor_dict, metadata = read_chimes_descriptors(a_path, natoms_path)

    # Optional: Save raw descriptor dictionary
    with open("chimes_atomic_descriptors.pkl", "wb") as f:
        pickle.dump(descriptor_dict, f)
    print(f"\nSaved raw atomic descriptors to: chimes_atomic_descriptors.pkl")

    # Step 2: Aggregate to structure level
    print(f"\n{'='*70}")
    print("Step 2: Aggregate to Structure-Level Descriptors")
    print(f"{'='*70}")

    aggregation_methods = ['mean_std', 'mean', 'bag_of_atoms']
    output_dir = "chimes_descriptors"
    os.makedirs(output_dir, exist_ok=True)

    for agg_method in aggregation_methods:
        print(f"\n{'-'*70}")
        print(f"Aggregation: {agg_method}")
        print(f"{'-'*70}")

        frame_indices, descriptors, agg_info = generate_structure_descriptors(
            descriptor_dict,
            aggregation_method=agg_method
        )

        # Standardize descriptors
        scaler = StandardScaler()
        descriptors_scaled = scaler.fit_transform(descriptors)

        # Replace any remaining NaN values with 0
        descriptors_scaled = np.nan_to_num(descriptors_scaled, nan=0.0)

        # Save descriptors
        output_file = f"{output_dir}/chimes_structure_descriptors_{agg_method}.npz"
        save_descriptors(
            frame_indices,
            descriptors_scaled,
            output_file,
            metadata={
                'aggregation_info': agg_info,
                'parsing_metadata': metadata,
                'standardized': True
            }
        )

        # Print statistics
        print(f"\nDescriptor statistics:")
        print(f"  Mean: {np.mean(descriptors_scaled):.6f}")
        print(f"  Std:  {np.std(descriptors_scaled):.6f}")
        print(f"  Min:  {np.min(descriptors_scaled):.6f}")
        print(f"  Max:  {np.max(descriptors_scaled):.6f}")

    print(f"\n{'='*70}")
    print("ChIMES descriptor processing complete!")
    print(f"Output directory: {output_dir}/")
    print(f"{'='*70}")

    # Usage note
    print(f"\nNext steps:")
    print(f"  1. Load descriptors: data = np.load('{output_dir}/chimes_structure_descriptors_mean_std.npz')")
    print(f"  2. Extract features: descriptors = data['descriptors']")
    print(f"  3. Use for ML: Pass to FPS sampling, clustering, or ML models")


if __name__ == "__main__":
    main()

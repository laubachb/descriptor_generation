# Descriptor Generation Examples

This directory contains clean, well-documented examples for generating atomic structure descriptors using the [DScribe](https://singroup.github.io/dscribe/) library. These descriptors are essential for machine learning on atomic structures, providing numerical representations that encode local and global structural information.

## Overview

**What are descriptors?**

Descriptors (also called fingerprints or features) are numerical representations of atomic structures that can be used as input for machine learning models. Good descriptors should be:
- **Invariant** to translation, rotation, and atom permutation
- **Unique** for different structures
- **Continuous** with respect to structural changes
- **Efficient** to compute

**Why use descriptors?**

Machine learning models require numerical input, but atomic structures are complex geometric objects. Descriptors bridge this gap by converting structures into fixed-length feature vectors that preserve important structural information while maintaining the necessary invariances.

## Available Examples

### 1. SOAP Descriptors (`soap_example.py`)

**Smooth Overlap of Atomic Positions (SOAP)** descriptors represent local atomic environments using spherical harmonics and radial basis functions.

**When to use:**
- General-purpose descriptor for most applications
- When local atomic environments are important
- For both small molecules and extended solids

**Parameters to tune:**
- `r_cut`: Cutoff radius (typically 4-6 Å)
- `n_max`: Number of radial basis functions (6-10)
- `l_max`: Maximum degree of spherical harmonics (6-10)

**Usage:**
```bash
python soap_example.py
```

**Output:** Atomic descriptors aggregated to structure-level using mean, mean_std, or bag_of_atoms methods.

### 2. ACSF Descriptors (`acsf_example.py`)

**Atom-Centered Symmetry Functions (ACSF)**, also known as Behler-Parrinello descriptors, use symmetry functions to encode radial and angular information.

**When to use:**
- When interpretability is important
- For neural network potential training
- When computational efficiency is critical
- Multi-element systems with distinct element behavior

**Parameters to tune:**
- `r_cut`: Cutoff radius (typically 5-7 Å)
- `g2_params`: Radial function parameters [eta, Rs]
- `g4_params`: Angular function parameters [eta, zeta, lambda]

**Usage:**
```bash
python acsf_example.py
```

**Output:** Atomic descriptors aggregated to structure-level representations.

### 3. MBTR Descriptors (`mbtr_example.py`)

**Many-Body Tensor Representation (MBTR)** encodes k-body correlations through distributions of geometric properties.

**When to use:**
- When global structure information is important
- For structure classification or property prediction
- When you want interpretable distance/angle distributions
- As a complement to local descriptors like SOAP

**Parameters to tune:**
- `k2`: 2-body terms (interatomic distances)
- `k3`: 3-body terms (bond angles)
- Grid resolution and weighting functions

**Usage:**
```bash
python mbtr_example.py
```

**Output:** Structure-level descriptors (one vector per structure).

### 4. ChIMES Descriptors (`chimes_example.py`)

**Chebyshev Interaction Model for Efficient Simulation (ChIMES)** generates atomic descriptors based on Chebyshev polynomial basis functions. This example shows how to process ChIMES output (A.txt) to create structure-level descriptors.

**When to use:**
- Working with ChIMES calculator output
- Processing molecular dynamics trajectories
- When you have pre-computed ChIMES descriptors
- Integration with ChIMES-based workflows

**Input format:**
- `A.txt`: Atomic descriptor matrix from ChIMES
- `natoms.txt`: Number of atoms per frame

**Usage:**
```bash
python chimes_example.py
```

**Output:** Structure-level descriptors aggregated from atomic ChIMES features.

**Note:** This example requires ChIMES output files. See the `chimes/` directory for working examples with real data.

### 5. QUESTS Descriptors (`quests_example.py`)

**QUESTS (Quick Uncertainty and Entropy via STructural Similarity)** provides model-free uncertainty and entropy estimation using k-nearest neighbor structural descriptors. This example demonstrates entropy analysis, diversity metrics, and information gap calculation.

**Key Features:**
- Fast k-NN based structural descriptor
- Information entropy and maximum entropy calculation
- Dataset diversity metrics
- Information gap analysis (train/test coverage)
- Model-free uncertainty quantification

**When to use:**
- Dataset diversity analysis
- Active learning and uncertainty quantification
- Dataset compression and redundancy detection
- Evaluating structural coverage
- Model-free entropy estimation

**Parameters:**
- `n_neighbors`: Number of nearest neighbors (typically 32)
- `cutoff`: Cutoff distance in angstrom (typically 5.0)
- `bandwidth`: Gaussian kernel bandwidth for entropy (default 0.015 1/Å)

**Usage:**
```bash
python quests_example.py
```

**Output:**
- QUESTS descriptors
- Information entropy and maximum entropy
- Diversity metrics (effective dataset size, pairwise distances)
- Information gap between training and test sets

**Installation:**
```bash
pip install quests
# Or from source:
git clone https://github.com/dskoda/quests
cd quests
pip install .
```

**References:**
- [GitHub Repository](https://github.com/dskoda/quests)
- [Documentation](https://dskoda.github.io/quests/)

### 6. FPS Sampling (`fps_sampling_example.py`)

**Farthest Point Sampling (FPS)** selects a diverse subset of structures from a dataset by iteratively choosing points that are maximally distant from already selected points.

**Key Features:**
- Ensures diverse structure selection
- Useful for dataset pruning
- Reproducible with random seeds
- Maintains good coverage of descriptor space

**When to use:**
- Dataset is too large for training
- Need representative subset for analysis
- Active learning workflows
- Creating diverse test sets

**Usage:**
```bash
python fps_sampling_example.py
```

**Output:** Selected structure subsets at various pruning ratios with diversity metrics.

## Quick Start

### Installation

Install required dependencies:

```bash
# Core dependencies for most examples
pip install dscribe ase scikit-learn scikit-matter pymatgen monty numpy scipy

# For QUESTS example (optional)
pip install quests
```

**Package versions:**
- dscribe >= 2.1.0
- ase >= 3.22.0
- scikit-learn >= 1.0.0
- scikit-matter >= 0.2.0
- quests >= 2024.6.21 (optional, for QUESTS example)
- scipy >= 1.7.0

### Basic Usage

All examples follow the same pattern:

1. **Load your structures** from a JSON file:
```python
from monty.serialization import loadfn
data = loadfn("data.json")  # Included in this directory
structures = [d["structure"] for d in data]
```

2. **Generate descriptors** using the appropriate script:
```bash
python soap_example.py
```

3. **Access outputs** in the generated directories:
   - `soap_descriptors/`
   - `acsf_descriptors/`
   - `mbtr_descriptors/`
   - `chimes_descriptors/`
   - `quests_results/`
   - `fps_selected/`

### Customization

Each script includes tunable parameters at the top of the `main()` function. Modify these to suit your specific needs:

- **Chemical species**: Update `species` list for your elements
- **Cutoff radii**: Adjust based on interaction ranges in your system
- **Aggregation methods**: Choose how to combine atomic descriptors
- **Pruning ratios**: Select dataset size for FPS sampling

## File Structure

```
descriptor_generation/
├── README.md                    # This file
├── data.json                    # Example structure data (214 Si structures)
├── soap_example.py             # SOAP descriptor generation
├── acsf_example.py             # ACSF/Behler descriptor generation
├── mbtr_example.py             # MBTR descriptor generation
├── chimes_example.py           # ChIMES descriptor processing
├── quests_example.py           # QUESTS descriptor and entropy analysis
└── fps_sampling_example.py    # Farthest point sampling
```

Generated outputs:
```
descriptor_generation/
├── soap_descriptors/
│   ├── soap_descriptors_mean.npz
│   ├── soap_descriptors_mean_std.npz
│   └── soap_descriptors_bag_of_atoms.npz
├── acsf_descriptors/
│   └── ...
├── mbtr_descriptors/
│   └── ...
├── chimes_descriptors/
│   └── chimes_structure_descriptors_mean_std.npz
├── quests_results/
│   ├── quests_descriptors.npz
│   └── quests_analysis.json
└── fps_selected/
    ├── selected_structures_10percent.json
    └── ...
```

## Descriptor Comparison

| Descriptor | Level | Use Case |
|-----------|-------|-----------------|
| **SOAP** | Atomic | General purpose, local environments |
| **ACSF** | Atomic | Neural network potentials, interpretable |
| **MBTR** | Structure | Global structure, distributions |
| **ChIMES** | Atomic | MD trajectories, pre-computed features |
| **QUESTS** | Structure | Entropy, diversity, uncertainty |

## Aggregation Methods

When converting atomic-level descriptors to structure-level:

- **`mean`**: Average over all atoms (simple, loses variance info)
- **`mean_std`**: Concatenate mean and standard deviation (captures distribution)
- **`sum`**: Sum over atoms (not size-normalized)
- **`bag_of_atoms`**: Percentile-based statistics (permutation invariant, robust)

**Recommendation**: Use `mean_std` or `bag_of_atoms` for best results.

## References

### DScribe Library
- Documentation: https://singroup.github.io/dscribe/
- Paper: https://doi.org/10.1016/j.cpc.2019.106949

### Sampling Methods
- **FPS**:
- scikit-matter: https://scikit-matter.readthedocs.io/

## Citation

If you use DScribe in your research, please cite:

```bibtex
@article{dscribe,
  title={DScribe: Library of descriptors for machine learning in materials science},
  author={Himanen, Lauri and J{\"a}ger, Marc OJ and Morooka, Eiaki V and
          Federici Canova, Filippo and Ranawat, Yashasvi S and Gao, David Z and
          Rinke, Patrick and Foster, Adam S},
  journal={Computer Physics Communications},
  volume={247},
  pages={106949},
  year={2020},
  publisher={Elsevier}
}
```

If you use QUESTS in your research, please cite:

```bibtex
@article{schwalbekoda2024information,
    title = {Information theory unifies atomistic machine learning, uncertainty quantification, and materials thermodynamics},
    author = {Schwalbe-Koda, Daniel and Hamel, Sebastien and Sadigh, Babak and Zhou, Fei and Lordi, Vincenzo},
    year = {2024},
    journal = {arXiv:2404.12367},
    url = {https://arxiv.org/abs/2404.12367},
}
```
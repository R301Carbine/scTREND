# scTREND

## Description
scTREND (single-cell time-resolved and condition-dependent hazard model) is a novel deep generative framework that integrates single-cell latent representations from a VAE with bulk-level cell-type proportions and hazard coefficients.
This enables the computation of patient-level risk scores and the identification of cell populations whose prognostic impact dynamically changes across time and clinical conditions.

Teppei Shimamura's lab, Institute of Science Tokyo, Tokyo, Japan

<p align="center">
  <img src="Overview_git.png" alt="Overview of the scTREND framework" width="1100">
</p>

## Model architecture
The model comprises three main components: VAE for latent representation of single cells, bulk deconvolution based on DeepCOLOR, and a conditional piecewise constant hazard model for time- and condition-dependent risk estimation.

## Requirements
Python >= 3.8.16

torch >= 1.13.1

lifelines >= 0.27.8

scanpy >= 1.9.5

pandas >= 1.5.3

numpy >= 1.23.5

matplotlib >= 3.7.2

scipy >= 1.10.1

## Installation

Install this checkout to use the bundled melanoma example:

```bash
python -m pip install .
```

## Application example

### Explanation of key functions
- `workflow.scTREND_preprocess`: Preprocesses single-cell and bulk RNA-seq data to identify highly variable genes and prepare the inputs required for scTREND, with optional incorporation of driver-gene information.

- `workflow.run_scTREND`: Runs the scTREND workflow, including model training and estimation of time- and condition-dependent hazard coefficients.

### Running scTREND
The [melanoma notebook](tutolial/Tutolial_scTREND.ipynb) loads one trained DNAH5 model and computes cell coefficients for the 7,186 GSE115978 reference cells. Run the notebook from the cloned repository. It downloads the public reference counts and annotations on first use. The model weights, ordered list of 5,000 genes, and fixed UMAP coordinates are included in the package.

The example uses patient split 0 from the full-reference TCGA-SKCM analysis. The expression model used all 459 patients. The hazard model used 235 patients for training, 112 for validation, and 112 for testing. The validation-selected fit used λβ = 0 and λγ = 1,000. The scaled survival-time intervals are [0, 0.5) and [0.5, 5].

A patient is DNAH5-positive if the matched specimen has a qualifying variant under the GDC nine-class nonsilent definition (223 patients). The remaining 236 had no recorded qualifying variant. The maps show the shared cell coefficient β and the additional coefficient γ for a DNAH5-positive patient. That patient's cell coefficient is β + γ.

<p align="center">
  <img src="SKCM_umap_celltype.png" alt="Cell type" width="1100">
</p>

<p align="center">
  <img src="umap_beta_per_bin.png" alt="Baseline contribution (beta)" width="1100">
</p>

<p align="center">
  <img src="umap_gamma_DNAH5_per_bin.png" alt="DNAH5-specific contribution (gamma)" width="1100">
</p>



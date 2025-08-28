<<<<<<< HEAD
# Crystall – Phase Prediction from Crystallographic Data

This repository contains a small pipeline for building datasets from the Crystallography Open Database (COD) and training models to predict crystallographic phases from two complementary views: structure factor magnitudes (reciprocal space) and electron density histograms (real space). A hybrid model combines both.

## Project layout
Core scripts are numbered in execution order. The `crystallography_data` directory stores downloaded CIFs and a SQLite database. The `results` directory collects trained models, CSV summaries and plots.

## Prerequisites
Python 3.10+ is recommended. Install dependencies with `pip install -r requirements.txt`. CUDA is optional; the scripts will use GPU automatically if available.

## Workflow
1) Run `01_data_pipeline.py` to search COD for non‑centrosymmetric structures, download CIF files, extract structure factors and electron density histograms, and populate `crystallography_data/crystal_structures.db`.

2) Train the structure‑factor model with `02_structure_factor_model.py`. This script performs 5‑fold cross‑validation, saves fold models under `results/models/` and writes CSV summaries and loss/phase‑error plots under `results/csv/` and `results/plots/`.

3) Train the electron‑density model with `03_electron_density_model.py`. It predicts a phase statistic from density histograms and includes ablations (constant baseline and shuffled histograms). Outputs are saved under `results/` similarly.

4) Train the knee‑enhanced electron‑density variant with `04_electron_density_knee_enhanced.py`. A knee filter is applied to histograms using `kneed` to emphasize informative regions. The script repeats training and ablations and saves consolidated figures and tables.

5) Train the hybrid model with `05_hybrid_model.py`. It fuses features from structure factors and density histograms to predict the target phase statistic, with the same 5‑fold setup and outputs.

## Data sources
The pipeline queries the Crystallography Open Database (COD) and downloads CIF files via HTTPS. Respect COD usage policies.

## Reproducibility notes
K‑fold splits use a fixed random seed. Exact results may vary due to library versions, GPU nondeterminism and dataset updates from COD.

## Results
Models, CSV summaries and figures are written under `results/` as the scripts run. Existing files are preserved unless a script explicitly overwrites fold artifacts.
=======
# Crystall – Phase Prediction from Crystallographic Data

This repository contains a small pipeline for building datasets from the Crystallography Open Database (COD) and training models to predict crystallographic phases from two complementary views: structure factor magnitudes (reciprocal space) and electron density histograms (real space). A hybrid model combines both.

## Project layout
Core scripts are numbered in execution order. The `crystallography_data` directory stores downloaded CIFs and a SQLite database. The `results` directory collects trained models, CSV summaries and plots.

## Prerequisites
Python 3.10+ is recommended. Install dependencies with `pip install -r requirements.txt`. CUDA is optional; the scripts will use GPU automatically if available.

## Workflow
1) Run `01_data_pipeline.py` to search COD for non‑centrosymmetric structures, download CIF files, extract structure factors and electron density histograms, and populate `crystallography_data/crystal_structures.db`.

2) Train the structure‑factor model with `02_structure_factor_model.py`. This script performs 5‑fold cross‑validation, saves fold models under `results/models/` and writes CSV summaries and loss/phase‑error plots under `results/csv/` and `results/plots/`.

3) Train the electron‑density model with `03_electron_density_model.py`. It predicts a phase statistic from density histograms and includes ablations (constant baseline and shuffled histograms). Outputs are saved under `results/` similarly.

4) Train the knee‑enhanced electron‑density variant with `04_electron_density_knee_enhanced.py`. A knee filter is applied to histograms using `kneed` to emphasize informative regions. The script repeats training and ablations and saves consolidated figures and tables.

5) Train the hybrid model with `05_hybrid_model.py`. It fuses features from structure factors and density histograms to predict the target phase statistic, with the same 5‑fold setup and outputs.

## Data sources
The pipeline queries the Crystallography Open Database (COD) and downloads CIF files via HTTPS. Respect COD usage policies.

## Reproducibility notes
K‑fold splits use a fixed random seed. Exact results may vary due to library versions, GPU nondeterminism and dataset updates from COD.

## Results
Models, CSV summaries and figures are written under `results/` as the scripts run. Existing files are preserved unless a script explicitly overwrites fold artifacts.
>>>>>>> 5cd99bd22ea908a01d0da1918237599125930117

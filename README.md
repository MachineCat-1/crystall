# Crystallography Phase Prediction Project

## Overview

This project implements machine learning models for crystallographic phase prediction in non-centrosymmetric structures. It includes data processing, model training, and performance evaluation components.

## Features

- **Data Pipeline**: Extract crystallographic data from COD database
- **Multiple Models**: Structure factor, electron density, and hybrid models
- **Performance Analysis**: Cross-validation and model comparison
- **Results Visualization**: Training curves and error distributions

## Project Structure

```
crystall/
│
├── 01_data_pipeline.py                  # Data collection (optional)
├── 02_structure_factor_model.py         # Structure factor model
├── 03_electron_density_model.py         # Electron density model
├── 04_electron_density_knee_enhanced.py # Enhanced electron density knee model
├── 05_hybrid_model.py                   # Hybrid model
├── requirements.txt                     # Dependencies
├── README.md                            # Project documentation
└── results/                             # Results (CSV, plots, models)
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

The project includes pre-populated data. Run these scripts in order:

```bash
python 02_structure_factor_model.py
python 03_electron_density_model.py
python 04_electron_density_knee_enhanced.py
python 05_hybrid_model.py
```

### Data Collection (Optional)

If you need to regenerate the database:

```bash
python 01_data_pipeline.py
```
## Technical Details

### Models
- **Structure Factor**: U-Net with 1D convolutions
- **Electron Density**: CNN with adaptive pooling
- **Hybrid**: Dual-branch network with feature fusion

### Training
- **Batch Size**: 32
- **Learning Rate**: 1e-4
- **Epochs**: 20-30
- **Cross-Validation**: 5-fold
- **Optimizer**: Adam

### Data
- **Resolution**: 2.0 Å
- **Structure Factors**: Max 10,000
- **Histogram Bins**: 100
- **Normalization**: Min-max

## Results

All results are saved in the `results/` directory:

- **CSV Files**: Training results and summaries
- **Plots**: Training curves and error distributions
- **Models**: Trained model weights

## Troubleshooting

| Issue                | Solution                          |
|----------------------|-----------------------------------|
| Database not found   | Run `python 01_data_pipeline.py`  |
| CUDA out of memory   | Reduce batch size or use CPU      |
| Import errors        | Run `pip install -r requirements.txt` |

## Files

- `01_data_pipeline.py`: Data collection from COD database
- `02_structure_factor_model.py`: Structure factor phase prediction
- `03_electron_density_model.py`: Electron density phase prediction
- `04_electron_density_knee_enhanced.py`: Enhanced electron density model
- `05_hybrid_model.py`: Combined model approach

---

**Author**: Qiming
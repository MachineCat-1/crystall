#!/usr/bin/env python3
"""
Hybrid Phase Prediction Model
=============================

Multi-input model using both structure factors and electron density histograms.

"""

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sqlite3
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings('ignore')

# Configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

db_path = Path("crystallography_data/crystal_structures.db")
if not db_path.exists():
    raise FileNotFoundError(f"Database file not found at: {db_path}")

# Hyperparameters
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
EPOCHS = 20
K_FOLDS = 5
RESOLUTION_LIMIT = 2.0


class HybridDataset(Dataset):
    """Dataset for hybrid model (structure factors + density histograms)."""
    
    def __init__(self, db_path: Path, cod_ids: List[str], max_sf_len: int = 5000):
        self.db_path = db_path
        self.cod_ids = cod_ids
        self.max_sf_len = max_sf_len
        self.n_bins = 100
        
    def __len__(self) -> int:
        return len(self.cod_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cod_id = self.cod_ids[idx]
        conn = sqlite3.connect(self.db_path)
        
        # Load structure factors
        sf_df = pd.read_sql_query(
            "SELECT magnitude, phase FROM structure_factors WHERE cod_id = ? ORDER BY h, k, l",
            conn, params=(cod_id,)
        )
        
        # Load density histogram
        hist_df = pd.read_sql_query(
            "SELECT density_value FROM density_histograms WHERE cod_id = ? ORDER BY bin_index",
            conn, params=(cod_id,)
        )
        conn.close()
        
        # Process structure factors
        if sf_df.empty:
            magnitudes = torch.zeros(self.max_sf_len, dtype=torch.float32)
            phases = torch.zeros(self.max_sf_len, dtype=torch.float32)
        else:
            magnitudes = torch.tensor(sf_df['magnitude'].values, dtype=torch.float32)
            phases = torch.tensor(sf_df['phase'].values, dtype=torch.float32)
            
            if len(magnitudes) > self.max_sf_len:
                magnitudes = magnitudes[:self.max_sf_len]
                phases = phases[:self.max_sf_len]
            elif len(magnitudes) < self.max_sf_len:
                pad_len = self.max_sf_len - len(magnitudes)
                magnitudes = torch.cat([magnitudes, torch.zeros(pad_len)])
                phases = torch.cat([phases, torch.zeros(pad_len)])
        
        if magnitudes.max() > 0:
            magnitudes = magnitudes / magnitudes.max()
        
        # Process density histogram
        if hist_df.empty:
            histogram = torch.zeros(self.n_bins, dtype=torch.float32)
        else:
            histogram = torch.tensor(hist_df['density_value'].values, dtype=torch.float32)
            if len(histogram) != self.n_bins:
                if len(histogram) > self.n_bins:
                    histogram = histogram[:self.n_bins]
                else:
                    padded = torch.zeros(self.n_bins)
                    padded[:len(histogram)] = histogram
                    histogram = padded
            
            if histogram.max() > 0:
                histogram = histogram / histogram.max()
        
        # Calculate average phase
        if len(phases) > 0:
            avg_phase = torch.mean(phases).unsqueeze(0)
        else:
            avg_phase = torch.zeros(1, dtype=torch.float32)
        
        return magnitudes, histogram, avg_phase


class HybridModel(nn.Module):
    """Hybrid model with dual-branch architecture."""
    
    def __init__(self, sf_len: int = 5000, hist_bins: int = 100):
        super(HybridModel, self).__init__()
        
        # Structure factor branch
        self.sf_branch = nn.Sequential(
            nn.Conv1d(1, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        # Density histogram branch
        self.density_branch = nn.Sequential(
            nn.Conv1d(1, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        # Fusion layers
        self.fusion = nn.Sequential(
            nn.Linear(256 + 128, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, sf_input: torch.Tensor, density_input: torch.Tensor) -> torch.Tensor:
        # Structure factor processing
        sf_input = sf_input.unsqueeze(1)
        sf_features = self.sf_branch(sf_input).squeeze(-1)
        
        # Density histogram processing
        density_input = density_input.unsqueeze(1)
        density_features = self.density_branch(density_input).squeeze(-1)
        
        # Feature fusion
        combined = torch.cat([sf_features, density_features], dim=1)
        output = self.fusion(combined)
        
        return output


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader) -> Tuple[List[float], List[float]]:
    """Train the hybrid model."""
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_loss = 0.0
        for sf_data, density_data, phases in train_loader:
            sf_data = sf_data.to(device)
            density_data = density_data.to(device)
            phases = phases.to(device)
            
            optimizer.zero_grad()
            outputs = model(sf_data, density_data)
            loss = criterion(outputs, phases)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for sf_data, density_data, phases in val_loader:
                sf_data = sf_data.to(device)
                density_data = density_data.to(device)
                phases = phases.to(device)
                
                outputs = model(sf_data, density_data)
                loss = criterion(outputs, phases)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")
    
    return train_losses, val_losses


def main():
    """Main training function."""
    print("Starting Hybrid Model Training...")
    
    # Create results directories
    results_dir = Path("results")
    csv_dir = results_dir / "csv"
    plots_dir = results_dir / "plots"
    models_dir = results_dir / "models"
    
    for dir_path in [csv_dir, plots_dir, models_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Load data
    conn = sqlite3.connect(db_path)
    structures_df = pd.read_sql_query(
        "SELECT * FROM structures WHERE is_centrosymmetric = 0 AND resolution_limit = ?",
        conn, params=(RESOLUTION_LIMIT,)
    )
    conn.close()
    
    if structures_df.empty:
        raise ValueError("No acentric structures found in database.")
    
    print(f"Loaded {len(structures_df)} non-centrosymmetric structures.")
    
    # Prepare data
    cod_ids = structures_df['cod_id'].tolist()
    dataset = HybridDataset(db_path, cod_ids)
    
    # K-fold cross-validation
    kfold = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    
    all_results = []
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(cod_ids)):
        print(f"\n=== Fold {fold + 1} ===")
        
        train_dataset = torch.utils.data.Subset(dataset, train_idx)
        val_dataset = torch.utils.data.Subset(dataset, val_idx)
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
        
        # Train model
        model = HybridModel()
        train_losses, val_losses = train_model(model, train_loader, val_loader)
        
        # Save model
        torch.save(model.state_dict(), models_dir / f"hybrid_model_fold_{fold+1}.pth")
        
        # Store results
        fold_result = {
            'fold': fold + 1,
            'final_train_loss': train_losses[-1],
            'final_val_loss': val_losses[-1],
            'min_val_loss': min(val_losses),
            'train_losses': train_losses,
            'val_losses': val_losses
        }
        fold_results.append(fold_result)
        all_results.append(fold_result)
    
    # Save results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(csv_dir / "hybrid_model_training_results.csv", index=False)
    
    # Create summary
    summary_df = pd.DataFrame({
        'Metric': ['Average Final Train Loss', 'Average Final Val Loss', 'Best Val Loss'],
        'Value': [
            results_df['final_train_loss'].mean(),
            results_df['final_val_loss'].mean(),
            results_df['min_val_loss'].min()
        ]
    })
    summary_df.to_csv(csv_dir / "hybrid_model_summary.csv", index=False)
    
    # Plot results
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    for fold_result in fold_results:
        plt.plot(fold_result['train_losses'], label=f'Fold {fold_result["fold"]}')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    for fold_result in fold_results:
        plt.plot(fold_result['val_losses'], label=f'Fold {fold_result["fold"]}')
    plt.title('Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(plots_dir / "hybrid_model_results.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Training completed!")
    print(f"Results saved to: {results_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Structure Factor Phase Prediction Model
=======================================

U-Net based model for phase prediction from structure factor magnitudes.

"""

import math
import os
import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from torch.utils.data import Dataset, DataLoader

# Configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

db_path = Path("crystallography_data") / "crystal_structures.db"
if not db_path.exists():
    raise FileNotFoundError(f"Database file not found at: {db_path}")

# Hyperparameters
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
EPOCHS = 20
K_FOLDS = 5
RESOLUTION_LIMIT = 2.0

# Load data
conn = sqlite3.connect(db_path)
structures_df = pd.read_sql_query(
    "SELECT * FROM structures WHERE is_centrosymmetric = 0 AND resolution_limit = ?", 
    conn, 
    params=(RESOLUTION_LIMIT,)
)
conn.close()

if structures_df.empty:
    raise ValueError("No acentric structures found in database.")

print(f"Loaded {len(structures_df)} non-centrosymmetric structures.")


def normalize_phase_to_pm180(phase):
    """Normalize phase to [-180°, 180°] range."""
    return ((phase + 180) % 360) - 180


def circular_mse_loss(pred, target, mask):
    """
    Circular MSE loss that handles phase wraparound at ±180°.
    
    Args:
        pred: predicted phases
        target: target phases
        mask: boolean mask (True for valid data, False for padding)
    """
    # Calculate angular difference
    diff = pred - target
    # Wrap difference to [-180, 180]
    diff = ((diff + 180) % 360) - 180
    # Square the difference
    squared_diff = diff ** 2
    # Apply mask to ignore padding positions
    masked_squared_diff = squared_diff * mask.float()
    # Calculate mean only over valid (non-padding) positions
    valid_count = mask.float().sum()
    if valid_count > 0:
        return masked_squared_diff.sum() / valid_count
    else:
        return torch.tensor(0.0, device=pred.device)


def calculate_phase_error(pred, target, mask):
    """
    Calculate phase error in degrees (RMSE).
    
    Args:
        pred: predicted phases
        target: target phases  
        mask: boolean mask (True for valid data, False for padding)
    """
    # Calculate angular difference
    diff = pred - target
    # Wrap difference to [-180, 180]
    diff = ((diff + 180) % 360) - 180
    # Square the difference
    squared_diff = diff ** 2
    # Apply mask to ignore padding positions
    masked_squared_diff = squared_diff * mask.float()
    # Calculate mean only over valid (non-padding) positions
    valid_count = mask.float().sum()
    if valid_count > 0:
        mse = masked_squared_diff.sum() / valid_count
        return torch.sqrt(mse).item()  # Return RMSE in degrees
    else:
        return 0.0


class StructureFactorDataset(Dataset):
    """Dataset for structure factor data."""
    
    def __init__(self, db_path: Path, cod_ids: List[str]):
        self.db_path = db_path
        self.cod_ids = cod_ids
        self.max_len = self._get_max_sf_len()

    def _get_max_sf_len(self) -> int:
        """Get maximum structure factor length."""
        max_len = 0
        conn = sqlite3.connect(self.db_path)
        for cod_id in self.cod_ids:
            df = pd.read_sql_query(
                "SELECT COUNT(*) as count FROM structure_factors WHERE cod_id = ?",
                conn, params=(cod_id,)
            )
            count = df['count'].iloc[0]
            max_len = max(max_len, count)
        conn.close()
        return max_len
    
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
        conn.close()
        
        if sf_df.empty:
            magnitudes = torch.zeros(self.max_len, dtype=torch.float32)
            phases = torch.zeros(self.max_len, dtype=torch.float32)
            mask = torch.zeros(self.max_len, dtype=torch.bool)
        else:
            magnitudes = torch.tensor(sf_df['magnitude'].values, dtype=torch.float32)
            phases = torch.tensor(sf_df['phase'].values, dtype=torch.float32)
            
            # Normalize phases to [-180°, 180°] range
            phases = torch.tensor([normalize_phase_to_pm180(p) for p in phases], dtype=torch.float32)
            
            # Create mask for valid data (True for real data, False for padding)
            original_len = len(magnitudes)
            mask = torch.ones(original_len, dtype=torch.bool)
            
            # Pad to max length
            if len(magnitudes) < self.max_len:
                pad_len = self.max_len - len(magnitudes)
                magnitudes = torch.cat([magnitudes, torch.zeros(pad_len)])
                phases = torch.cat([phases, torch.zeros(pad_len)])
                # Extend mask with False for padding positions
                mask = torch.cat([mask, torch.zeros(pad_len, dtype=torch.bool)])
            elif len(magnitudes) > self.max_len:
                magnitudes = magnitudes[:self.max_len]
                phases = phases[:self.max_len]
                mask = mask[:self.max_len]
        
        # Normalize magnitudes
        if magnitudes.max() > 0:
            magnitudes = magnitudes / magnitudes.max()
        
        return magnitudes, phases, mask


class UNet1D(nn.Module):
    """1D U-Net for phase prediction."""
    
    def __init__(self, input_size: int):
        super(UNet1D, self).__init__()
        
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv1d(1, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 64, 3, padding=1),
            nn.ReLU()
        )
        self.enc2 = nn.Sequential(
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.ReLU()
        )
        self.enc3 = nn.Sequential(
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(256, 256, 3, padding=1),
            nn.ReLU()
        )
        
        # Decoder
        self.dec3 = nn.Sequential(
            nn.ConvTranspose1d(256, 128, 2, stride=2),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.ReLU()
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose1d(128, 64, 2, stride=2),
            nn.Conv1d(64, 64, 3, padding=1),
            nn.ReLU()
        )
        self.dec1 = nn.Sequential(
            nn.Conv1d(64, 1, 3, padding=1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder path
        enc1 = self.enc1(x)
        enc2 = self.enc2(enc1)
        enc3 = self.enc3(enc2)
        
        # Decoder path with skip connections
        dec3 = self.dec3(enc3)
        dec2 = self.dec2(dec3)
        dec1 = self.dec1(dec2)
        
        return dec1


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader) -> Tuple[List[float], List[float], float]:
    """Train the model and return final validation phase error."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_loss = 0.0
        for magnitudes, phases, mask in train_loader:
            magnitudes = magnitudes.to(device).unsqueeze(1)  # Add channel dimension
            phases = phases.to(device).unsqueeze(1)
            mask = mask.to(device).unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(magnitudes)
            loss = circular_mse_loss(outputs, phases, mask)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for magnitudes, phases, mask in val_loader:
                magnitudes = magnitudes.to(device).unsqueeze(1)
                phases = phases.to(device).unsqueeze(1)
                mask = mask.to(device).unsqueeze(1)
                
                outputs = model(magnitudes)
                loss = circular_mse_loss(outputs, phases, mask)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")
    
    # Calculate final validation phase error in degrees
    model.eval()
    total_phase_error = 0.0
    total_batches = 0
    
    with torch.no_grad():
        for magnitudes, phases, mask in val_loader:
            magnitudes = magnitudes.to(device).unsqueeze(1)
            phases = phases.to(device).unsqueeze(1)
            mask = mask.to(device).unsqueeze(1)
            
            outputs = model(magnitudes)
            phase_error = calculate_phase_error(outputs, phases, mask)
            total_phase_error += phase_error
            total_batches += 1
    
    final_phase_error = total_phase_error / total_batches if total_batches > 0 else 0.0
    
    return train_losses, val_losses, final_phase_error


def main():
    """Main training function."""
    print("Starting Structure Factor Model Training...")
    
    # Create results directories
    results_dir = Path("results")
    csv_dir = results_dir / "csv"
    plots_dir = results_dir / "plots"
    models_dir = results_dir / "models"
    
    for dir_path in [csv_dir, plots_dir, models_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Prepare data
    cod_ids = structures_df['cod_id'].tolist()
    dataset = StructureFactorDataset(db_path, cod_ids)
    
    # K-fold cross-validation
    kfold = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    
    all_results = []
    fold_results = []
    fold_phase_errors = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(cod_ids)):
        print(f"\n=== Fold {fold + 1} ===")
        
        train_dataset = torch.utils.data.Subset(dataset, train_idx)
        val_dataset = torch.utils.data.Subset(dataset, val_idx)
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
        
        # Train model
        model = UNet1D(dataset.max_len)
        train_losses, val_losses, phase_error = train_model(model, train_loader, val_loader)
        
        print(f"Fold {fold + 1} - Final validation phase error: {phase_error:.2f}°")
        
        # Save model
        torch.save(model.state_dict(), models_dir / f"structure_factor_model_fold_{fold+1}.pth")
        
        # Store results
        fold_result = {
            'fold': fold + 1,
            'final_train_loss': train_losses[-1],
            'final_val_loss': val_losses[-1],
            'min_val_loss': min(val_losses),
            'phase_error_degrees': phase_error,
            'train_losses': train_losses,
            'val_losses': val_losses
        }
        fold_results.append(fold_result)
        all_results.append(fold_result)
        fold_phase_errors.append(phase_error)
    
    # Save results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(csv_dir / "structure_factor_training_results.csv", index=False)
    
    # Create summary
    summary_df = pd.DataFrame({
        'Metric': ['Average Final Train Loss', 'Average Final Val Loss', 'Best Val Loss', 'Average Phase Error (degrees)'],
        'Value': [
            results_df['final_train_loss'].mean(),
            results_df['final_val_loss'].mean(),
            results_df['min_val_loss'].min(),
            results_df['phase_error_degrees'].mean()
        ]
    })
    summary_df.to_csv(csv_dir / "structure_factor_summary.csv", index=False)
    
    # Plot results
    plt.figure(figsize=(18, 4))
    
    # Training and validation loss
    plt.subplot(1, 3, 1)
    for fold_result in fold_results:
        plt.plot(fold_result['train_losses'], label=f'Fold {fold_result["fold"]}')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 3, 2)
    for fold_result in fold_results:
        plt.plot(fold_result['val_losses'], label=f'Fold {fold_result["fold"]}')
    plt.title('Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Phase error comparison bar chart
    plt.subplot(1, 3, 3)
    fold_numbers = [f'Fold {i+1}' for i in range(K_FOLDS)]
    bars = plt.bar(fold_numbers, fold_phase_errors, color='skyblue', edgecolor='navy', alpha=0.7)
    
    # Add value labels on top of each bar
    for i, (bar, error) in enumerate(zip(bars, fold_phase_errors)):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{error:.2f}', ha='center', va='bottom', fontweight='bold')
    
    plt.title('Validation Phase Error Across 5-Fold Cross-Validation')
    plt.xlabel('Fold Number')
    plt.ylabel('Validation Phase Error (degrees)')
    plt.grid(axis='y', alpha=0.3)
    plt.ylim(0, max(fold_phase_errors) * 1.15)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "structure_factor_training_loss.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create separate phase error plot
    plt.figure(figsize=(10, 6))
    bars = plt.bar(fold_numbers, fold_phase_errors, color='skyblue', edgecolor='navy', alpha=0.7)
    
    # Add value labels on top of each bar
    for i, (bar, error) in enumerate(zip(bars, fold_phase_errors)):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{error:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    plt.title('Validation Phase Error Across 5-Fold Cross-Validation', fontsize=14, fontweight='bold')
    plt.xlabel('Fold Number', fontsize=12)
    plt.ylabel('Validation Phase Error (degrees)', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    plt.ylim(0, max(fold_phase_errors) * 1.15)
    
    # Add average line
    avg_error = np.mean(fold_phase_errors)
    plt.axhline(y=avg_error, color='red', linestyle='--', alpha=0.8, 
                label=f'Average: {avg_error:.2f}°')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(plots_dir / "structure_factor_phase_error.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Training completed!")
    print(f"Results saved to: {results_dir}")
    print(f"Average phase error across all folds: {np.mean(fold_phase_errors):.2f}°")


if __name__ == "__main__":
    main()

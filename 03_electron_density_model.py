#!/usr/bin/env python3
"""
Electron Density Phase Prediction Model
=======================================

CNN model for phase prediction from electron density histograms.
Includes ablation studies to validate histogram information content.

"""

import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple
import random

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


class ElectronDensityDataset(Dataset):
    """Dataset for electron density histogram data."""
    
    def __init__(self, db_path: Path, cod_ids: List[str], shuffle_histograms: bool = False):
        self.db_path = db_path
        self.cod_ids = cod_ids
        self.n_bins = 100
        self.shuffle_histograms = shuffle_histograms
        
        # Pre-load all histograms for shuffling if needed
        if self.shuffle_histograms:
            self._preload_histograms()

    def _preload_histograms(self):
        """Pre-load all histograms for shuffling experiments."""
        self.histograms = []
        conn = sqlite3.connect(self.db_path)
        
        for cod_id in self.cod_ids:
            hist_df = pd.read_sql_query(
                "SELECT density_value FROM density_histograms WHERE cod_id = ? ORDER BY bin_index",
                conn, params=(cod_id,)
            )
            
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
            
            self.histograms.append(histogram)
        
        conn.close()
        
        # Shuffle the histograms while keeping original order for phases
        self.shuffled_indices = list(range(len(self.histograms)))
        random.shuffle(self.shuffled_indices)

    def __len__(self) -> int:
        return len(self.cod_ids)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        cod_id = self.cod_ids[idx]
        conn = sqlite3.connect(self.db_path)
        
        if self.shuffle_histograms:
            # Use pre-loaded shuffled histogram
            histogram = self.histograms[self.shuffled_indices[idx]]
        else:
            # Load density histogram normally
            hist_df = pd.read_sql_query(
                "SELECT density_value FROM density_histograms WHERE cod_id = ? ORDER BY bin_index",
                conn, params=(cod_id,)
            )
            
            # Process histogram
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
        
        # Load phases for average calculation (always use correct phases)
        phase_df = pd.read_sql_query(
            "SELECT phase FROM structure_factors WHERE cod_id = ?",
            conn, params=(cod_id,)
        )
        conn.close()
        
        # Calculate average phase
        if phase_df.empty:
            avg_phase = torch.zeros(1, dtype=torch.float32)
        else:
            phases = torch.tensor(phase_df['phase'].values, dtype=torch.float32)
            avg_phase = torch.mean(phases).unsqueeze(0)
        
        return histogram, avg_phase


class DensityCNN(nn.Module):
    """CNN for electron density histogram processing."""
    
    def __init__(self, input_size: int = 100):
        super(DensityCNN, self).__init__()
        
        self.features = nn.Sequential(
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
        
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)  # Add channel dimension
        x = self.features(x)
        x = x.squeeze(-1)  # Remove spatial dimension
        x = self.classifier(x)
        return x


class ConstantBaseline(nn.Module):
    """Constant baseline that always predicts the training set mean."""
    
    def __init__(self, train_mean: float):
        super(ConstantBaseline, self).__init__()
        self.train_mean = nn.Parameter(torch.tensor([train_mean]), requires_grad=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        return self.train_mean.expand(batch_size, 1)


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader) -> Tuple[List[float], List[float]]:
    """Train the model."""
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_loss = 0.0
        for histograms, phases in train_loader:
            histograms = histograms.to(device)
            phases = phases.to(device)
            
            optimizer.zero_grad()
            outputs = model(histograms)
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
            for histograms, phases in val_loader:
                histograms = histograms.to(device)
                phases = phases.to(device)
                
                outputs = model(histograms)
                loss = criterion(outputs, phases)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")
    
    return train_losses, val_losses


def evaluate_baseline(val_loader: DataLoader, train_mean: float) -> float:
    """Evaluate constant baseline performance."""
    criterion = nn.MSELoss()
    baseline = ConstantBaseline(train_mean).to(device)
    
    total_loss = 0.0
    with torch.no_grad():
        for histograms, phases in val_loader:
            histograms = histograms.to(device)
            phases = phases.to(device)
            
            outputs = baseline(histograms)
            loss = criterion(outputs, phases)
            total_loss += loss.item()
    
    return total_loss / len(val_loader)


def calculate_train_mean(train_loader: DataLoader) -> float:
    """Calculate the mean of training targets."""
    all_phases = []
    for _, phases in train_loader:
        all_phases.extend(phases.numpy().flatten())
    return np.mean(all_phases)


def main():
    """Main training function with ablation studies."""
    print("Starting Electron Density Model Training with Ablation Studies...")
    
    # Create results directories
    results_dir = Path("results")
    csv_dir = results_dir / "csv"
    plots_dir = results_dir / "plots"
    models_dir = results_dir / "models"
    
    for dir_path in [csv_dir, plots_dir, models_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Prepare data
    cod_ids = structures_df['cod_id'].tolist()
    
    # K-fold cross-validation
    kfold = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    
    all_results = []
    fold_results = []
    ablation_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(cod_ids)):
        print(f"\n=== Fold {fold + 1} ===")
        
        # Normal dataset
        dataset = ElectronDensityDataset(db_path, cod_ids)
        train_dataset = torch.utils.data.Subset(dataset, train_idx)
        val_dataset = torch.utils.data.Subset(dataset, val_idx)
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
        
        # Calculate training mean for baseline
        train_mean = calculate_train_mean(train_loader)
        print(f"Training set mean phase: {train_mean:.6f}")
        
        # 1. Train normal CNN model
        print("Training CNN model...")
        model = DensityCNN()
        train_losses, val_losses = train_model(model, train_loader, val_loader)
        
        # Save model
        torch.save(model.state_dict(), models_dir / f"electron_density_model_fold_{fold+1}.pth")
        
        # 2. Evaluate constant baseline
        print("Evaluating constant baseline...")
        baseline_loss = evaluate_baseline(val_loader, train_mean)
        
        # 3. Evaluate shuffled histogram ablation
        print("Evaluating shuffled histogram ablation...")
        shuffled_dataset = ElectronDensityDataset(db_path, cod_ids, shuffle_histograms=True)
        shuffled_train_dataset = torch.utils.data.Subset(shuffled_dataset, train_idx)
        shuffled_val_dataset = torch.utils.data.Subset(shuffled_dataset, val_idx)
        
        shuffled_train_loader = DataLoader(shuffled_train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        shuffled_val_loader = DataLoader(shuffled_val_dataset, batch_size=BATCH_SIZE, shuffle=False)
        
        shuffled_model = DensityCNN()
        shuffled_train_losses, shuffled_val_losses = train_model(shuffled_model, shuffled_train_loader, shuffled_val_loader)
        
        # Store results
        fold_result = {
            'fold': fold + 1,
            'cnn_final_train_loss': train_losses[-1],
            'cnn_final_val_loss': val_losses[-1],
            'cnn_min_val_loss': min(val_losses),
            'baseline_val_loss': baseline_loss,
            'shuffled_final_val_loss': shuffled_val_losses[-1],
            'shuffled_min_val_loss': min(shuffled_val_losses),
            'train_losses': train_losses,
            'val_losses': val_losses,
            'shuffled_val_losses': shuffled_val_losses
        }
        fold_results.append(fold_result)
        all_results.append(fold_result)
        
        # Calculate improvement ratios
        cnn_vs_baseline = (baseline_loss - min(val_losses)) / baseline_loss * 100
        shuffled_vs_baseline = (baseline_loss - min(shuffled_val_losses)) / baseline_loss * 100
        cnn_vs_shuffled = (min(shuffled_val_losses) - min(val_losses)) / min(shuffled_val_losses) * 100
        
        ablation_result = {
            'fold': fold + 1,
            'cnn_best_val_loss': min(val_losses),
            'baseline_val_loss': baseline_loss,
            'shuffled_best_val_loss': min(shuffled_val_losses),
            'cnn_vs_baseline_improvement': cnn_vs_baseline,
            'shuffled_vs_baseline_improvement': shuffled_vs_baseline,
            'cnn_vs_shuffled_improvement': cnn_vs_shuffled,
            'train_mean': train_mean
        }
        ablation_results.append(ablation_result)
        
        print(f"Fold {fold + 1} Results:")
        print(f"  CNN best val loss: {min(val_losses):.6f}")
        print(f"  Baseline val loss: {baseline_loss:.6f}")
        print(f"  Shuffled best val loss: {min(shuffled_val_losses):.6f}")
        print(f"  CNN vs Baseline improvement: {cnn_vs_baseline:.2f}%")
        print(f"  CNN vs Shuffled improvement: {cnn_vs_shuffled:.2f}%")
    
    # Save results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(csv_dir / "electron_density_training_results.csv", index=False)
    
    ablation_df = pd.DataFrame(ablation_results)
    ablation_df.to_csv(csv_dir / "electron_density_ablation_results.csv", index=False)
    
    # Create comprehensive summary
    summary_data = {
        'Metric': [
            'CNN Average Final Val Loss',
            'CNN Best Val Loss (across all folds)',
            'Baseline Average Val Loss',
            'Shuffled Average Final Val Loss',
            'CNN vs Baseline Avg Improvement (%)',
            'CNN vs Shuffled Avg Improvement (%)',
            'Histogram Information Significance'
        ],
        'Value': [
            results_df['cnn_final_val_loss'].mean(),
            results_df['cnn_min_val_loss'].min(),
            ablation_df['baseline_val_loss'].mean(),
            ablation_df['shuffled_best_val_loss'].mean(),
            ablation_df['cnn_vs_baseline_improvement'].mean(),
            ablation_df['cnn_vs_shuffled_improvement'].mean(),
            "Significant" if ablation_df['cnn_vs_shuffled_improvement'].mean() > 5 else "Marginal"
        ]
    }
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(csv_dir / "electron_density_summary.csv", index=False)
    
    # Create comprehensive plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Training and validation curves
    for fold_result in fold_results:
        axes[0, 0].plot(fold_result['train_losses'], label=f'Fold {fold_result["fold"]}', alpha=0.7)
    axes[0, 0].set_title('CNN Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    
    for fold_result in fold_results:
        axes[0, 1].plot(fold_result['val_losses'], label=f'Fold {fold_result["fold"]}', alpha=0.7)
    axes[0, 1].set_title('CNN Validation Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    
    # Shuffled validation curves
    for fold_result in fold_results:
        axes[0, 2].plot(fold_result['shuffled_val_losses'], label=f'Fold {fold_result["fold"]}', alpha=0.7)
    axes[0, 2].set_title('Shuffled Histogram Validation Loss')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Loss')
    axes[0, 2].legend()
    
    # Comparison bar plots
    methods = ['CNN', 'Baseline', 'Shuffled']
    avg_losses = [
        ablation_df['cnn_best_val_loss'].mean(),
        ablation_df['baseline_val_loss'].mean(),
        ablation_df['shuffled_best_val_loss'].mean()
    ]
    
    bars = axes[1, 0].bar(methods, avg_losses, color=['green', 'red', 'orange'])
    axes[1, 0].set_title('Average Validation Loss Comparison')
    axes[1, 0].set_ylabel('Loss')
    for bar, loss in zip(bars, avg_losses):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                       f'{loss:.4f}', ha='center', va='bottom')
    
    # Improvement percentages
    improvements = [
        ablation_df['cnn_vs_baseline_improvement'].mean(),
        ablation_df['cnn_vs_shuffled_improvement'].mean()
    ]
    improvement_labels = ['CNN vs Baseline', 'CNN vs Shuffled']
    
    bars = axes[1, 1].bar(improvement_labels, improvements, color=['blue', 'purple'])
    axes[1, 1].set_title('Performance Improvements (%)')
    axes[1, 1].set_ylabel('Improvement (%)')
    for bar, imp in zip(bars, improvements):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                       f'{imp:.1f}%', ha='center', va='bottom')
    
    # Box plot of fold variations
    data_to_plot = [
        ablation_df['cnn_best_val_loss'].tolist(),
        ablation_df['baseline_val_loss'].tolist(),
        ablation_df['shuffled_best_val_loss'].tolist()
    ]
    
    box_plot = axes[1, 2].boxplot(data_to_plot, labels=methods, patch_artist=True)
    colors = ['lightgreen', 'lightcoral', 'lightsalmon']
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
    axes[1, 2].set_title('Loss Distribution Across Folds')
    axes[1, 2].set_ylabel('Loss')
    
    plt.tight_layout()
    plt.savefig(plots_dir / "electron_density_ablation_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nResults saved to: {results_dir}")
    print("Training and ablation studies completed!")


if __name__ == "__main__":
    main()

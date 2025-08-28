#!/usr/bin/env python3
"""
Enhanced Electron Density Phase Prediction Model with Knee Filter
==================================================================

CNN model for phase prediction from knee-filtered electron density histograms.
Uses the training methodology from 03 but applies the knee filter from 05.
Includes comprehensive ablation studies and visualizations.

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
from kneed import KneeLocator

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


def safe_improvement_calculation(baseline, test):
    """Safely calculate improvement percentage."""
    if abs(baseline) < 1e-8:  # Very small baseline
        if abs(test) < 1e-8:  # Both very small
            return 0.0
        else:
            return -100.0 if test > baseline else 100.0
    return (baseline - test) / abs(baseline) * 100


class KneeFilterProcessor:
    """Knee filter processor for density histograms (adapted from 05 file)."""
    
    def __init__(self, n_bins: int = 100):
        self.n_bins = n_bins
    
    def apply_knee_filter_to_histogram(self, histogram: np.ndarray) -> Tuple[np.ndarray, float]:
        """Apply knee filter to histogram."""
        if histogram.max() == 0:
            return histogram.astype(np.float32), 0.0
        
        # Method 1: Direct histogram filtering
        filtered_hist1, threshold1 = self._apply_knee_to_histogram_direct(histogram)
        
        # Method 2: Density reconstruction filtering
        filtered_hist2, threshold2 = self._apply_knee_to_reconstructed_density(histogram)
        
        # Choose better result
        if self._evaluate_filter_quality(filtered_hist1) > self._evaluate_filter_quality(filtered_hist2):
            return filtered_hist1, threshold1
        else:
            return filtered_hist2, threshold2
    
    def _apply_knee_to_histogram_direct(self, histogram: np.ndarray) -> Tuple[np.ndarray, float]:
        """Apply knee filter directly to histogram."""
        cumulative = np.cumsum(histogram)
        if cumulative[-1] == 0:
            return histogram.astype(np.float32), 0.0
        
        cumulative_norm = cumulative / cumulative[-1]
        x = np.arange(len(cumulative_norm))
        
        try:
            knee_idx = KneeLocator(x, cumulative_norm,
                                  curve="convex", direction="increasing").knee
        except:
            knee_idx = None
        
        if knee_idx is not None:
            threshold_ratio = knee_idx / len(histogram)
            filtered_hist = histogram.copy()
            filtered_hist[:knee_idx] = filtered_hist[:knee_idx] * 0.1
        else:
            threshold_ratio = 0.3
            knee_idx = int(len(histogram) * threshold_ratio)
            filtered_hist = histogram.copy()
            filtered_hist[:knee_idx] = filtered_hist[:knee_idx] * 0.2
        
        return filtered_hist.astype(np.float32), threshold_ratio
    
    def _apply_knee_to_reconstructed_density(self, histogram: np.ndarray) -> Tuple[np.ndarray, float]:
        """Apply knee filter after density reconstruction."""
        density_values = self._reconstruct_density(histogram)
        
        if len(density_values) == 0:
            return histogram.astype(np.float32), 0.0
        
        density_sorted = np.sort(density_values)
        x = np.arange(density_sorted.size)
        
        try:
            knee_idx = KneeLocator(x, density_sorted,
                                  curve="convex", direction="increasing").knee
        except:
            knee_idx = None
        
        if knee_idx is not None:
            threshold = density_sorted[knee_idx]
            filtered_values = density_values[density_values >= threshold]
            threshold_ratio = threshold / density_sorted.max() if density_sorted.max() > 0 else 0
        else:
            threshold = np.percentile(density_values, 30)
            filtered_values = density_values[density_values >= threshold]
            threshold_ratio = threshold / density_sorted.max() if density_sorted.max() > 0 else 0
        
        if len(filtered_values) > 0:
            filtered_hist, _ = np.histogram(filtered_values, bins=self.n_bins, density=True)
        else:
            filtered_hist = np.zeros(self.n_bins)
        
        return filtered_hist.astype(np.float32), threshold_ratio
    
    def _reconstruct_density(self, histogram: np.ndarray) -> np.ndarray:
        """Reconstruct density values from histogram."""
        if histogram.max() == 0:
            return np.array([])
        
        density_range = np.linspace(0, 1, len(histogram))
        reconstructed_values = []
        total_points = 10000
        
        for i, count in enumerate(histogram):
            if count > 0:
                weight = count / histogram.sum()
                num_points = max(1, int(weight * total_points))
                
                if num_points == 1:
                    values = [density_range[i]]
                else:
                    bin_start = density_range[i] - 0.5/len(histogram)
                    bin_end = density_range[i] + 0.5/len(histogram)
                    values = np.random.uniform(bin_start, bin_end, num_points)
                
                reconstructed_values.extend(values)
        
        return np.array(reconstructed_values)
    
    def _evaluate_filter_quality(self, filtered_hist: np.ndarray) -> float:
        """Evaluate filtering quality."""
        if filtered_hist.max() == 0:
            return 0.0
        
        hist_norm = filtered_hist / filtered_hist.sum()
        entropy = -np.sum(hist_norm * np.log(hist_norm + 1e-10))
        non_zero_ratio = np.sum(filtered_hist > 0) / len(filtered_hist)
        
        return entropy * non_zero_ratio


class ElectronDensityDataset(Dataset):
    """Dataset for electron density histogram data with optional knee filtering."""
    
    def __init__(self, db_path: Path, cod_ids: List[str], shuffle_histograms: bool = False, 
                 use_knee_filter: bool = False):
        self.db_path = db_path
        self.cod_ids = cod_ids
        self.n_bins = 100
        self.shuffle_histograms = shuffle_histograms
        self.use_knee_filter = use_knee_filter
        self.knee_processor = KneeFilterProcessor() if use_knee_filter else None
        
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
            
            # Apply knee filter if enabled
            if self.use_knee_filter and self.knee_processor:
                histogram_np = histogram.numpy()
                filtered_histogram, _ = self.knee_processor.apply_knee_filter_to_histogram(histogram_np)
                histogram = torch.tensor(filtered_histogram, dtype=torch.float32)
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
            
            # Apply knee filter if enabled
            if self.use_knee_filter and self.knee_processor:
                histogram_np = histogram.numpy()
                filtered_histogram, _ = self.knee_processor.apply_knee_filter_to_histogram(histogram_np)
                histogram = torch.tensor(filtered_histogram, dtype=torch.float32)
                if histogram.max() > 0:
                    histogram = histogram / histogram.max()
        
        # Load phases and use a more robust target metric
        phase_df = pd.read_sql_query(
            "SELECT phase FROM structure_factors WHERE cod_id = ?",
            conn, params=(cod_id,)
        )
        conn.close()
        
        # Calculate phase statistics as target (more robust than simple mean)
        if phase_df.empty:
            phase_target = torch.zeros(1, dtype=torch.float32)
        else:
            phases = torch.tensor(phase_df['phase'].values, dtype=torch.float32)
            # Normalize phases to [-180, 180] range
            phases = torch.tensor([normalize_phase_to_pm180(p.item()) for p in phases])
            
            # Use RMS phase as target (always positive, more informative than mean)
            phase_rms = torch.sqrt(torch.mean(phases**2))
            phase_target = phase_rms.unsqueeze(0)
        
        return histogram, phase_target


class DensityCNN(nn.Module):
    """CNN for electron density histogram processing (same as 03)."""
    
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
        for histograms, targets in train_loader:
            histograms = histograms.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(histograms)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for histograms, targets in val_loader:
                histograms = histograms.to(device)
                targets = targets.to(device)
                
                outputs = model(histograms)
                loss = criterion(outputs, targets)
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
        for histograms, targets in val_loader:
            histograms = histograms.to(device)
            targets = targets.to(device)
            
            outputs = baseline(histograms)
            loss = criterion(outputs, targets)
            total_loss += loss.item()
    
    return total_loss / len(val_loader)


def calculate_train_mean(train_loader: DataLoader) -> float:
    """Calculate the mean of training targets."""
    all_targets = []
    for _, targets in train_loader:
        all_targets.extend(targets.numpy().flatten())
    return np.mean(all_targets)


def main():
    """Main training function with knee filter enhancement and ablation studies."""
    print("Starting Enhanced Electron Density Model Training with Knee Filter...")
    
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
        
        fold_data = {}
        
        # Test both original and knee-filtered datasets
        for filter_type in ['original', 'knee_filtered']:
            print(f"\nTraining with {filter_type} histograms...")
            use_filter = (filter_type == 'knee_filtered')
            
            # Normal dataset
            dataset = ElectronDensityDataset(db_path, cod_ids, use_knee_filter=use_filter)
            train_dataset = torch.utils.data.Subset(dataset, train_idx)
            val_dataset = torch.utils.data.Subset(dataset, val_idx)
            
            train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
            
            # Calculate training mean for baseline
            train_mean = calculate_train_mean(train_loader)
            print(f"Training set mean target: {train_mean:.6f}")
            
            # 1. Train CNN model
            print(f"Training CNN model with {filter_type} data...")
            model = DensityCNN()
            train_losses, val_losses = train_model(model, train_loader, val_loader)
            
            # Save best model
            if filter_type == 'knee_filtered':
                torch.save(model.state_dict(), models_dir / f"knee_filtered_electron_density_model_fold_{fold+1}.pth")
            
            # 2. Evaluate constant baseline
            print("Evaluating constant baseline...")
            baseline_loss = evaluate_baseline(val_loader, train_mean)
            
            # 3. Evaluate shuffled histogram ablation
            print(f"Evaluating shuffled {filter_type} histogram ablation...")
            shuffled_dataset = ElectronDensityDataset(db_path, cod_ids, shuffle_histograms=True, use_knee_filter=use_filter)
            shuffled_train_dataset = torch.utils.data.Subset(shuffled_dataset, train_idx)
            shuffled_val_dataset = torch.utils.data.Subset(shuffled_dataset, val_idx)
            
            shuffled_train_loader = DataLoader(shuffled_train_dataset, batch_size=BATCH_SIZE, shuffle=True)
            shuffled_val_loader = DataLoader(shuffled_val_dataset, batch_size=BATCH_SIZE, shuffle=False)
            
            shuffled_model = DensityCNN()
            shuffled_train_losses, shuffled_val_losses = train_model(shuffled_model, shuffled_train_loader, shuffled_val_loader)
            
            # Store results
            fold_data[filter_type] = {
                'train_losses': train_losses,
                'val_losses': val_losses,
                'shuffled_val_losses': shuffled_val_losses,
                'baseline_loss': baseline_loss,
                'train_mean': train_mean,
                'final_train_loss': train_losses[-1],
                'final_val_loss': val_losses[-1],
                'min_val_loss': min(val_losses),
                'shuffled_final_val_loss': shuffled_val_losses[-1],
                'shuffled_min_val_loss': min(shuffled_val_losses)
            }
            
            print(f"{filter_type.title()} Results:")
            print(f"  CNN best val loss: {min(val_losses):.6f}")
            print(f"  Baseline val loss: {baseline_loss:.6f}")
            print(f"  Shuffled best val loss: {min(shuffled_val_losses):.6f}")
        
        # Calculate improvements and comparisons using safe calculation
        original_data = fold_data['original']
        knee_data = fold_data['knee_filtered']
        
        # Original improvements
        orig_vs_baseline = safe_improvement_calculation(original_data['baseline_loss'], original_data['min_val_loss'])
        orig_vs_shuffled = safe_improvement_calculation(original_data['shuffled_min_val_loss'], original_data['min_val_loss'])
        
        # Knee filter improvements
        knee_vs_baseline = safe_improvement_calculation(knee_data['baseline_loss'], knee_data['min_val_loss'])
        knee_vs_shuffled = safe_improvement_calculation(knee_data['shuffled_min_val_loss'], knee_data['min_val_loss'])
        
        # Knee vs Original comparison
        knee_vs_original = safe_improvement_calculation(original_data['min_val_loss'], knee_data['min_val_loss'])
        
        fold_result = {
            'fold': fold + 1,
            'original_final_train_loss': original_data['final_train_loss'],
            'original_final_val_loss': original_data['final_val_loss'],
            'original_min_val_loss': original_data['min_val_loss'],
            'original_baseline_loss': original_data['baseline_loss'],
            'original_shuffled_final_val_loss': original_data['shuffled_final_val_loss'],
            'original_shuffled_min_val_loss': original_data['shuffled_min_val_loss'],
            'knee_final_train_loss': knee_data['final_train_loss'],
            'knee_final_val_loss': knee_data['final_val_loss'],
            'knee_min_val_loss': knee_data['min_val_loss'],
            'knee_baseline_loss': knee_data['baseline_loss'],
            'knee_shuffled_final_val_loss': knee_data['shuffled_final_val_loss'],
            'knee_shuffled_min_val_loss': knee_data['shuffled_min_val_loss'],
            'original_train_losses': original_data['train_losses'],
            'original_val_losses': original_data['val_losses'],
            'original_shuffled_val_losses': original_data['shuffled_val_losses'],
            'knee_train_losses': knee_data['train_losses'],
            'knee_val_losses': knee_data['val_losses'],
            'knee_shuffled_val_losses': knee_data['shuffled_val_losses']
        }
        fold_results.append(fold_result)
        all_results.append(fold_result)
        
        ablation_result = {
            'fold': fold + 1,
            'original_best_val_loss': original_data['min_val_loss'],
            'original_baseline_loss': original_data['baseline_loss'],
            'original_shuffled_best_val_loss': original_data['shuffled_min_val_loss'],
            'knee_best_val_loss': knee_data['min_val_loss'],
            'knee_baseline_loss': knee_data['baseline_loss'],
            'knee_shuffled_best_val_loss': knee_data['shuffled_min_val_loss'],
            'original_vs_baseline_improvement': orig_vs_baseline,
            'original_vs_shuffled_improvement': orig_vs_shuffled,
            'knee_vs_baseline_improvement': knee_vs_baseline,
            'knee_vs_shuffled_improvement': knee_vs_shuffled,
            'knee_vs_original_improvement': knee_vs_original,
            'original_train_mean': original_data['train_mean'],
            'knee_train_mean': knee_data['train_mean']
        }
        ablation_results.append(ablation_result)
        
        print(f"\nFold {fold + 1} Comparison:")
        print(f"  Original CNN vs Baseline improvement: {orig_vs_baseline:.2f}%")
        print(f"  Original CNN vs Shuffled improvement: {orig_vs_shuffled:.2f}%")
        print(f"  Knee Filter CNN vs Baseline improvement: {knee_vs_baseline:.2f}%")
        print(f"  Knee Filter CNN vs Shuffled improvement: {knee_vs_shuffled:.2f}%")
        print(f"  Knee Filter vs Original improvement: {knee_vs_original:.2f}%")
    
    # Save results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(csv_dir / "knee_enhanced_electron_density_training_results.csv", index=False)
    
    ablation_df = pd.DataFrame(ablation_results)
    ablation_df.to_csv(csv_dir / "knee_enhanced_electron_density_ablation_results.csv", index=False)
    
    # Create comprehensive summary
    summary_data = {
        'Metric': [
            'Original CNN Average Final Val Loss',
            'Knee Filter CNN Average Final Val Loss',
            'Original CNN Best Val Loss (across all folds)',
            'Knee Filter CNN Best Val Loss (across all folds)',
            'Original Baseline Average Val Loss',
            'Knee Filter Baseline Average Val Loss',
            'Original Shuffled Average Final Val Loss',
            'Knee Filter Shuffled Average Final Val Loss',
            'Original CNN vs Baseline Avg Improvement (%)',
            'Knee Filter CNN vs Baseline Avg Improvement (%)',
            'Original CNN vs Shuffled Avg Improvement (%)',
            'Knee Filter CNN vs Shuffled Avg Improvement (%)',
            'Knee Filter vs Original Avg Improvement (%)',
            'Knee Filter Enhancement Significance'
        ],
        'Value': [
            results_df['original_final_val_loss'].mean(),
            results_df['knee_final_val_loss'].mean(),
            results_df['original_min_val_loss'].min(),
            results_df['knee_min_val_loss'].min(),
            ablation_df['original_baseline_loss'].mean(),
            ablation_df['knee_baseline_loss'].mean(),
            ablation_df['original_shuffled_best_val_loss'].mean(),
            ablation_df['knee_shuffled_best_val_loss'].mean(),
            ablation_df['original_vs_baseline_improvement'].mean(),
            ablation_df['knee_vs_baseline_improvement'].mean(),
            ablation_df['original_vs_shuffled_improvement'].mean(),
            ablation_df['knee_vs_shuffled_improvement'].mean(),
            ablation_df['knee_vs_original_improvement'].mean(),
            "Significant" if ablation_df['knee_vs_original_improvement'].mean() > 3 else "Marginal"
        ]
    }
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(csv_dir / "knee_enhanced_electron_density_summary.csv", index=False)
    
    # Create comprehensive plots (following 03's visualization style)
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    
    # Top row: Training curves
    for fold_result in fold_results:
        axes[0, 0].plot(fold_result['original_train_losses'], label=f'Original Fold {fold_result["fold"]}', alpha=0.7)
    axes[0, 0].set_title('Original CNN Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    
    for fold_result in fold_results:
        axes[0, 1].plot(fold_result['knee_train_losses'], label=f'Knee Filter Fold {fold_result["fold"]}', alpha=0.7)
    axes[0, 1].set_title('Knee Filter CNN Training Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    
    # Training loss comparison
    for fold_result in fold_results:
        axes[0, 2].plot(fold_result['original_train_losses'], label=f'Original F{fold_result["fold"]}', alpha=0.7, linestyle='-')
        axes[0, 2].plot(fold_result['knee_train_losses'], label=f'Knee F{fold_result["fold"]}', alpha=0.7, linestyle='--')
    axes[0, 2].set_title('Training Loss Comparison')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Loss')
    axes[0, 2].legend()
    
    # Middle row: Validation curves
    for fold_result in fold_results:
        axes[1, 0].plot(fold_result['original_val_losses'], label=f'Original Fold {fold_result["fold"]}', alpha=0.7)
    axes[1, 0].set_title('Original CNN Validation Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    
    for fold_result in fold_results:
        axes[1, 1].plot(fold_result['knee_val_losses'], label=f'Knee Filter Fold {fold_result["fold"]}', alpha=0.7)
    axes[1, 1].set_title('Knee Filter CNN Validation Loss')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].legend()
    
    # Validation loss comparison
    for fold_result in fold_results:
        axes[1, 2].plot(fold_result['original_val_losses'], label=f'Original F{fold_result["fold"]}', alpha=0.7, linestyle='-')
        axes[1, 2].plot(fold_result['knee_val_losses'], label=f'Knee F{fold_result["fold"]}', alpha=0.7, linestyle='--')
    axes[1, 2].set_title('Validation Loss Comparison')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('Loss')
    axes[1, 2].legend()
    
    # Bottom row: Performance analysis
    methods = ['Original\nCNN', 'Knee Filter\nCNN', 'Original\nBaseline', 'Knee Filter\nBaseline']
    avg_losses = [
        ablation_df['original_best_val_loss'].mean(),
        ablation_df['knee_best_val_loss'].mean(),
        ablation_df['original_baseline_loss'].mean(),
        ablation_df['knee_baseline_loss'].mean()
    ]
    
    colors = ['blue', 'red', 'lightblue', 'lightcoral']
    bars = axes[2, 0].bar(methods, avg_losses, color=colors)
    axes[2, 0].set_title('Average Validation Loss Comparison')
    axes[2, 0].set_ylabel('Loss')
    axes[2, 0].tick_params(axis='x', rotation=45)
    for bar, loss in zip(bars, avg_losses):
        axes[2, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(avg_losses)*0.01, 
                       f'{loss:.4f}', ha='center', va='bottom', fontsize=8)
    
    # Improvement percentages
    improvements = [
        ablation_df['original_vs_baseline_improvement'].mean(),
        ablation_df['knee_vs_baseline_improvement'].mean(),
        ablation_df['original_vs_shuffled_improvement'].mean(),
        ablation_df['knee_vs_shuffled_improvement'].mean()
    ]
    improvement_labels = ['Original vs\nBaseline', 'Knee vs\nBaseline', 'Original vs\nShuffled', 'Knee vs\nShuffled']
    
    bars = axes[2, 1].bar(improvement_labels, improvements, color=['blue', 'red', 'green', 'orange'])
    axes[2, 1].set_title('Performance Improvements (%)')
    axes[2, 1].set_ylabel('Improvement (%)')
    axes[2, 1].tick_params(axis='x', rotation=45)
    for bar, imp in zip(bars, improvements):
        axes[2, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(improvements)*0.02, 
                       f'{imp:.1f}%', ha='center', va='bottom', fontsize=8)
    
    # Box plot of fold variations
    data_to_plot = [
        ablation_df['original_best_val_loss'].tolist(),
        ablation_df['knee_best_val_loss'].tolist(),
        ablation_df['original_shuffled_best_val_loss'].tolist(),
        ablation_df['knee_shuffled_best_val_loss'].tolist()
    ]
    
    box_plot = axes[2, 2].boxplot(data_to_plot, tick_labels=['Original\nCNN', 'Knee Filter\nCNN', 'Original\nShuffled', 'Knee Filter\nShuffled'], patch_artist=True)
    colors = ['lightblue', 'lightcoral', 'lightgreen', 'lightsalmon']
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
    axes[2, 2].set_title('Loss Distribution Across Folds')
    axes[2, 2].set_ylabel('Loss')
    axes[2, 2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "knee_enhanced_electron_density_comprehensive_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create additional focused comparison plot
    fig2, axes2 = plt.subplots(2, 2, figsize=(15, 12))
    
    # Phase error comparison
    original_phase_errors = []
    knee_phase_errors = []
    for fold_result in fold_results:
        original_phase_errors.append(fold_result['original_min_val_loss'])
        knee_phase_errors.append(fold_result['knee_min_val_loss'])
    
    x_pos = np.arange(len(fold_results))
    width = 0.35
    
    axes2[0, 0].bar(x_pos - width/2, original_phase_errors, width, label='Original', color='blue', alpha=0.7)
    axes2[0, 0].bar(x_pos + width/2, knee_phase_errors, width, label='Knee Filter', color='red', alpha=0.7)
    axes2[0, 0].set_title('Phase Prediction Error by Fold')
    axes2[0, 0].set_xlabel('Fold')
    axes2[0, 0].set_ylabel('Best Validation Loss')
    axes2[0, 0].set_xticks(x_pos)
    axes2[0, 0].set_xticklabels([f'Fold {i+1}' for i in range(len(fold_results))])
    axes2[0, 0].legend()
    
    # Loss distribution comparison
    data_for_hist = [
        ablation_df['original_best_val_loss'].tolist(),
        ablation_df['knee_best_val_loss'].tolist()
    ]
    
    axes2[0, 1].hist(data_for_hist, bins=10, label=['Original', 'Knee Filter'], 
                     color=['blue', 'red'], alpha=0.7, edgecolor='black')
    axes2[0, 1].set_title('Loss Distribution Comparison')
    axes2[0, 1].set_xlabel('Best Validation Loss')
    axes2[0, 1].set_ylabel('Frequency')
    axes2[0, 1].legend()
    
    # Information content comparison
    info_content_orig = ablation_df['original_vs_shuffled_improvement'].tolist()
    info_content_knee = ablation_df['knee_vs_shuffled_improvement'].tolist()
    
    axes2[1, 0].scatter(info_content_orig, info_content_knee, alpha=0.7, s=100)
    axes2[1, 0].plot([min(info_content_orig + info_content_knee), max(info_content_orig + info_content_knee)], 
                     [min(info_content_orig + info_content_knee), max(info_content_orig + info_content_knee)], 
                     'k--', alpha=0.5, label='Equal Performance')
    axes2[1, 0].set_xlabel('Original Information Content (%)')
    axes2[1, 0].set_ylabel('Knee Filter Information Content (%)')
    axes2[1, 0].set_title('Information Content Comparison')
    axes2[1, 0].legend()
    
    # Improvement summary
    knee_improvement = ablation_df['knee_vs_original_improvement'].mean()
    info_enhancement = ablation_df['knee_vs_shuffled_improvement'].mean() - ablation_df['original_vs_shuffled_improvement'].mean()
    
    summary_metrics = ['Knee vs Original\nImprovement', 'Information\nEnhancement']
    summary_values = [knee_improvement, info_enhancement]
    
    colors = ['green' if val > 0 else 'red' for val in summary_values]
    bars = axes2[1, 1].bar(summary_metrics, summary_values, color=colors, alpha=0.7)
    axes2[1, 1].set_title('Knee Filter Enhancement Summary')
    axes2[1, 1].set_ylabel('Improvement (%)')
    axes2[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
    for bar, val in zip(bars, summary_values):
        axes2[1, 1].text(bar.get_x() + bar.get_width()/2, 
                        val + (abs(val)*0.1 if val >= 0 else -abs(val)*0.1), 
                        f'{val:.1f}%', ha='center', va='bottom' if val >= 0 else 'top')
    
    plt.tight_layout()
    plt.savefig(plots_dir / "knee_enhanced_electron_density_phase_error.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nResults saved to: {results_dir}")
    print("Knee-enhanced training and comprehensive ablation studies completed!")


if __name__ == "__main__":
    main()

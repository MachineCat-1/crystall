#!/usr/bin/env python3
"""
Crystallography Open Database (COD) Data Pipeline
=================================================

This module provides a framework for querying the COD database,
downloading CIF files, and extracting crystallographic data for 
machine learning applications focused on phase problem solving.

The pipeline transforms structural data into two key representations:
1. Reciprocal space: structure factor magnitudes and phases
2. Real space: electron density maps and histograms

"""

import requests
import sqlite3
import numpy as np
import pandas as pd
import os
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from urllib.parse import urljoin
import logging

# Crystallographic computation libraries
try:
    from pymatgen.io.cif import CifParser
    from pymatgen.core import Structure
    from pymatgen.analysis.diffraction.xrd import XRDCalculator
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
except ImportError:
    print("Warning: pymatgen not installed. Install with: pip install pymatgen")
try:
    import gemmi  # Alternative CIF parser with excellent performance
except ImportError:
    print("Warning: gemmi not installed. Install with: pip install gemmi")


@dataclass
class StructureData:
    """Container for processed crystallographic data."""
    cod_id: str
    space_group: str
    is_centrosymmetric: bool
    cell_parameters: Dict[str, float]
    structure_factors: Dict[str, np.ndarray]  # h,k,l indices -> |F|, phase
    electron_density_histogram: np.ndarray
    resolution_limit: float
    

class CODQuery:
    """Handles querying the Crystallography Open Database."""
    
    def __init__(self, base_url="https://www.crystallography.net/cod/"):
        self.base_url = base_url
        self.session  = requests.Session()
        logging.basicConfig(level=logging.INFO)
        self.logger   = logging.getLogger(__name__)

    def search_acentric_structures(self,
                                max_results: int = 1000,
                                include_duplicates: bool = True,
                                include_errors: bool = True,
                                include_theoretical: bool = True
                                ) -> list[str]:

        result_url = urljoin(self.base_url, "result")
        logger = logging.getLogger(__name__)

        acentric_sgs = [
            'P1', 'P21', 'P212121', 'C2', 'Cc', 'P3', 'P31', 'P32', 'R3',
            'P312', 'P321', 'P3112', 'P3121', 'P3212', 'P3221', 'R32',
            'P3m1', 'P31m', 'P3c1', 'P31c', 'R3m', 'R3c',
            'P4', 'P41', 'P42', 'P43', 'I4', 'I41', 'P422', 'P4212',
            'I422', 'I4122', 'P4mm', 'P4bm', 'P42cm', 'P42nm', 'P4cc',
            'P4nc', 'P42mc', 'P42bc', 'I4mm', 'I4cm', 'I41md', 'I41cd',
            'P6', 'P61', 'P65', 'P62', 'P64', 'P63', 'P622', 'P6122',
            'P6522', 'P6222', 'P6422', 'P6322', 'P6mm', 'P6cc', 'P63cm',
            'P63mc', 'P23', 'F23', 'I23', 'P213', 'I213', 'P432', 'P4232',
            'F432', 'F4132', 'I432', 'P4332', 'P4132', 'I4132'
        ]

        common_params = {
            'include_duplicates': '1' if include_duplicates else '0',
            'include_errors':     '1' if include_errors     else '0',
            'include_theoretical':'1' if include_theoretical else '0',
            'format': 'json'
        }

        cod_ids: list[str] = []

        for sg in acentric_sgs:
            if len(cod_ids) >= max_results:
                break

            sg_num = gemmi.SpaceGroup(sg).number
            params = {**common_params, 'space_group_number': sg_num}

            try:
                r = self.session.get(result_url, params=params, timeout=30)
                r.raise_for_status()

                #Real ID in field 'file'
                for entry in r.json():
                    cid = entry.get('file')  
                    if cid and cid not in cod_ids:
                        cod_ids.append(cid)
                        if len(cod_ids) >= max_results:
                            break

                logger.info(f"[{sg:<8} #{sg_num:3d}] cumulative {len(cod_ids)}")
                time.sleep(0.2)  

            except Exception as e:
                logger.warning(f"Query {sg} failed: {e}")

        logger.info(f"Finally get {len(cod_ids)} acentric COD IDs")
        return cod_ids[:max_results]
    
    def download_cif(self, cod_id: str, output_dir: Path) -> Optional[Path]:
        """Download a CIF file from COD."""
        
        # COD CIF files are accessible via direct URL pattern
        cif_url = f"{self.base_url}cif/{cod_id}.cif"
        output_path = output_dir / f"{cod_id}.cif"
        
        try:
            response = self.session.get(cif_url, timeout=30)
            response.raise_for_status()
            
            # Save the CIF file content
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(response.text)
            
            self.logger.info(f"Downloaded {cod_id}.cif")
            return output_path
            
        except Exception as e:
            self.logger.error(f"Failed to download {cod_id}: {e}")
            return None


class CrystallographicProcessor:
    """Processes CIF files to extract machine learning training data."""
    
    def __init__(self, resolution_limit: float = 2.0):
        """Initialize the processor."""
        self.resolution_limit = resolution_limit
        self.logger = logging.getLogger(__name__)
    
    def process_cif(self, cif_path: Path) -> Optional[StructureData]:
        """Extract all relevant data from a CIF file."""
        
        try:
            # Parse the CIF file using pymatgen
            parser = CifParser(str(cif_path))
            structures = parser.get_structures()
            
            if not structures:
                self.logger.warning(f"No structures found in {cif_path}")
                return None
            
            # Take the first structure (CIF files can contain multiple)
            structure = structures[0]
            cod_id = cif_path.stem
            
            # Analyze symmetry properties
            analyzer = SpacegroupAnalyzer(structure)
            space_group = analyzer.get_space_group_symbol()
            is_centrosymmetric = analyzer.is_laue()
            
            # Extract unit cell parameters
            lattice = structure.lattice
            cell_params = {
                'a': lattice.a,
                'b': lattice.b, 
                'c': lattice.c,
                'alpha': lattice.alpha,
                'beta': lattice.beta,
                'gamma': lattice.gamma,
                'volume': lattice.volume
            }
            
            # Calculate structure factors (reciprocal space data)
            structure_factors = self._calculate_structure_factors(structure)
            
            # Calculate electron density histogram (real space data)
            density_histogram = self._calculate_electron_density_histogram(structure)
            
            return StructureData(
                cod_id=cod_id,
                space_group=space_group,
                is_centrosymmetric=is_centrosymmetric,
                cell_parameters=cell_params,
                structure_factors=structure_factors,
                electron_density_histogram=density_histogram,
                resolution_limit=self.resolution_limit
            )
            
        except Exception as e:
            self.logger.error(f"Error processing {cif_path}: {e}")
            return None
    
    def _calculate_structure_factors(self, structure: Structure) -> Dict[str, np.ndarray]:
        """Calculate structure factors for the given resolution limit."""
        
        # Generate all reflections within resolution limit
        hkl_list = []
        magnitudes = []
        phases = []
        
        # Calculate maximum indices based on resolution and cell parameters
        lattice = structure.lattice
        max_h = int(np.ceil(lattice.a / self.resolution_limit))
        max_k = int(np.ceil(lattice.b / self.resolution_limit))
        max_l = int(np.ceil(lattice.c / self.resolution_limit))
        
        for h in range(-max_h, max_h + 1):
            for k in range(-max_k, max_k + 1):
                for l in range(-max_l, max_l + 1):
                    if h == 0 and k == 0 and l == 0:
                        continue
                    
                    # Calculate d-spacing for this reflection
                    d_spacing = lattice.d_hkl([h, k, l])
                    
                    if d_spacing >= self.resolution_limit:
                        # Calculate structure factor using crystallographic formula
                        f_hkl = self._compute_structure_factor(structure, h, k, l)
                        
                        hkl_list.append([h, k, l])
                        magnitudes.append(abs(f_hkl))
                        phases.append(np.angle(f_hkl) * 180 / np.pi)  # Convert to degrees
        
        return {
            'hkl_indices': np.array(hkl_list),
            'magnitudes': np.array(magnitudes),
            'phases': np.array(phases)
        }
    
    def _compute_structure_factor(self, structure: Structure, h: int, k: int, l: int) -> complex:
        """Compute the structure factor F(hkl) for a given reflection."""
        
        structure_factor = 0.0 + 0.0j
        
        for site in structure:
            # Fractional coordinates
            x, y, z = site.frac_coords
            
            # Atomic scattering factor (simplified - could use tabulated values)
            f_atomic = self._get_atomic_scattering_factor(site.species_string)
            
            # Phase factor: exp(2πi * (hx + ky + lz))
            phase = 2 * np.pi * (h * x + k * y + l * z)
            structure_factor += f_atomic * np.exp(1j * phase)
        
        return structure_factor
    
    def _get_atomic_scattering_factor(self, element: str) -> float:
        """Simplified atomic scattering factors."""
        # Simplified scattering factors (number of electrons)
        scattering_factors = {
            'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'P': 15, 'S': 16,
            'Cl': 17, 'K': 19, 'Ca': 20, 'Fe': 26, 'Ni': 28, 'Cu': 29,
            'Zn': 30, 'Br': 35, 'I': 53
        }
        return scattering_factors.get(element, 6)  # Default to carbon
    
    def _calculate_electron_density_histogram(self, structure: Structure, 
                                            grid_size: int = 64, 
                                            n_bins: int = 100) -> np.ndarray:
        """Calculate electron density histogram for real space analysis."""
        
        # Create a grid for electron density calculation
        lattice = structure.lattice
        
        # Generate grid points in fractional coordinates
        x = np.linspace(0, 1, grid_size)
        y = np.linspace(0, 1, grid_size)
        z = np.linspace(0, 1, grid_size)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # Calculate electron density at each grid point
        density = np.zeros_like(X)
        
        for site in structure:
            fx, fy, fz = site.frac_coords
            
            # Simple Gaussian approximation for atomic electron density
            # In practice, you might use more sophisticated atomic form factors
            sigma = 0.1  # Atomic radius parameter
            atomic_number = self._get_atomic_scattering_factor(site.species_string)
            
            # Calculate distance from each grid point to this atom
            dx = X - fx
            dy = Y - fy
            dz = Z - fz
            
            # Handle periodic boundary conditions
            dx = np.where(dx > 0.5, dx - 1, dx)
            dx = np.where(dx < -0.5, dx + 1, dx)
            dy = np.where(dy > 0.5, dy - 1, dy)
            dy = np.where(dy < -0.5, dy + 1, dy)
            dz = np.where(dz > 0.5, dz - 1, dz)
            dz = np.where(dz < -0.5, dz + 1, dz)
            
            # Convert to Cartesian distances
            cart_coords = lattice.get_cartesian_coords(np.stack([dx, dy, dz], axis=-1))
            distances = np.linalg.norm(cart_coords, axis=-1)
            
            # Add Gaussian-shaped electron density
            density += atomic_number * np.exp(-distances**2 / (2 * sigma**2))
        
        # Create histogram of density values
        hist, bins = np.histogram(density.flatten(), bins=n_bins, density=True)
        
        return hist


class DatabaseManager:
    """Manages storage and retrieval of processed crystallographic data."""
    
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.logger = logging.getLogger(__name__)
        self._initialize_database()
    
    def _initialize_database(self):
        """Create database tables if they don't exist."""
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Table for basic structure information
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS structures (
                cod_id TEXT PRIMARY KEY,
                space_group TEXT,
                is_centrosymmetric BOOLEAN,
                cell_a REAL,
                cell_b REAL,
                cell_c REAL,
                cell_alpha REAL,
                cell_beta REAL,
                cell_gamma REAL,
                cell_volume REAL,
                resolution_limit REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Table for structure factors (reciprocal space data)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS structure_factors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cod_id TEXT,
                h INTEGER,
                k INTEGER,
                l INTEGER,
                magnitude REAL,
                phase REAL,
                FOREIGN KEY (cod_id) REFERENCES structures (cod_id)
            )
        ''')
        
        # Table for electron density histograms (real space data)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS density_histograms (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cod_id TEXT,
                bin_index INTEGER,
                density_value REAL,
                FOREIGN KEY (cod_id) REFERENCES structures (cod_id)
            )
        ''')
        
        # Create indices for efficient querying
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_space_group ON structures (space_group)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_centrosymmetric ON structures (is_centrosymmetric)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_structure_factors_cod ON structure_factors (cod_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_density_histograms_cod ON density_histograms (cod_id)')
        
        conn.commit()
        conn.close()
    
    def store_structure_data(self, data: StructureData):
        """Store processed structure data in the database."""
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # Insert basic structure information
            cursor.execute('''
                INSERT OR REPLACE INTO structures 
                (cod_id, space_group, is_centrosymmetric, cell_a, cell_b, cell_c,
                 cell_alpha, cell_beta, cell_gamma, cell_volume, resolution_limit)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                data.cod_id,
                data.space_group,
                data.is_centrosymmetric,
                data.cell_parameters['a'],
                data.cell_parameters['b'],
                data.cell_parameters['c'],
                data.cell_parameters['alpha'],
                data.cell_parameters['beta'],
                data.cell_parameters['gamma'],
                data.cell_parameters['volume'],
                data.resolution_limit
            ))
            
            # Clear existing structure factors and density data for this structure
            cursor.execute('DELETE FROM structure_factors WHERE cod_id = ?', (data.cod_id,))
            cursor.execute('DELETE FROM density_histograms WHERE cod_id = ?', (data.cod_id,))
            
            # Insert structure factors
            hkl_indices = data.structure_factors['hkl_indices']
            magnitudes = data.structure_factors['magnitudes']
            phases = data.structure_factors['phases']
            
            for i in range(len(hkl_indices)):
                h, k, l = hkl_indices[i]
                cursor.execute('''
                    INSERT INTO structure_factors (cod_id, h, k, l, magnitude, phase)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (data.cod_id, int(h), int(k), int(l), magnitudes[i], phases[i]))
            
            # Insert electron density histogram
            for i, density_value in enumerate(data.electron_density_histogram):
                cursor.execute('''
                    INSERT INTO density_histograms (cod_id, bin_index, density_value)
                    VALUES (?, ?, ?)
                ''', (data.cod_id, i, density_value))
            
            conn.commit()
            self.logger.info(f"Stored data for structure {data.cod_id}")
            
        except Exception as e:
            conn.rollback()
            self.logger.error(f"Error storing data for {data.cod_id}: {e}")
            raise
        finally:
            conn.close()
    
    def get_training_data(self, centrosymmetric: Optional[bool] = None) -> pd.DataFrame:
        """Retrieve structure data for machine learning training."""
        
        conn = sqlite3.connect(self.db_path)
        
        query = "SELECT * FROM structures"
        params = []
        
        if centrosymmetric is not None:
            query += " WHERE is_centrosymmetric = ?"
            params.append(centrosymmetric)
        
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        
        return df


def main():
    """Main pipeline execution function."""
    
    # Set up directories
    data_dir = Path("crystallography_data")
    cif_dir = data_dir / "cif_files"
    cif_dir.mkdir(parents=True, exist_ok=True)
    
    db_path = data_dir / "crystal_structures.db"
    
    # Initialize components
    cod_query = CODQuery()
    processor = CrystallographicProcessor(resolution_limit=2.0)
    db_manager = DatabaseManager(db_path)
    
    print("Starting COD data pipeline for acentric structures...")
    
    # Step 1: Search for suitable structures
    print("Searching for non-centrosymmetric structures...")
    cod_ids = cod_query.search_acentric_structures(max_results=1000)
    print(f"Found {len(cod_ids)} candidate structures")
    
    # Step 2: Download and process structures
    processed_count = 0
    failed_count = 0
    
    for i, cod_id in enumerate(cod_ids):
        print(f"Processing structure {i+1}/{len(cod_ids)}: {cod_id}")
        
        # Download CIF file
        cif_path = cod_query.download_cif(cod_id, cif_dir)
        if not cif_path:
            failed_count += 1
            continue
        
        # Process crystallographic data
        structure_data = processor.process_cif(cif_path)
        if not structure_data:
            failed_count += 1
            continue
        
        # Store in database
        try:
            db_manager.store_structure_data(structure_data)
            processed_count += 1
        except Exception as e:
            print(f"Database error for {cod_id}: {e}")
            failed_count += 1
    
    print(f"\nPipeline completed:")
    print(f"Successfully processed: {processed_count} structures")
    print(f"Failed: {failed_count} structures")
    
    # Step 3: Verify the database
    training_data = db_manager.get_training_data(centrosymmetric=False)
    print(f"\nNon-centrosymmetric structures in database: {len(training_data)}")
    
    if len(training_data) > 0:
        print("\nSpace group distribution:")
        print(training_data['space_group'].value_counts().head(10))


if __name__ == "__main__":
    main()
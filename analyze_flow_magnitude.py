#!/usr/bin/env python3
"""
Script to analyze the histogram of scene flow magnitudes in the AV2 validation dataset.
"""

import sys
import os
sys.path.append('/root/autodl-tmp/trajsegnew/src')

import torch
import numpy as np
from datasets.seg_dataset import SegValDataset

def main():
    data_dir = "/root/autodl-tmp/av2_seg/seg_val"
    
    # Create dataset
    dataset = SegValDataset(data_dir)
    
    print(f"Dataset size: {len(dataset)}")
    
    # For quick analysis, randomly sample 100 samples
    num_samples = min(1000, len(dataset))
    import random
    random_indices = random.sample(range(len(dataset)), num_samples)
    print(f"Randomly analyzing {num_samples} samples...")
    
    all_magnitudes = []
    
    for i, idx in enumerate(random_indices):
        sample = dataset[idx]
        
        flow = sample['flow'].numpy()  # [N, 3]
        points = sample['pc'].numpy()  # [N, 3]
        # Calculate magnitudes
        magnitudes = np.linalg.norm(flow, axis=1)  # [N]
        
        all_magnitudes.extend(magnitudes)
        
        if i % 20 == 0:
            print(f"Processed {i}/{num_samples} samples")
    
    # Convert to numpy array
    all_magnitudes = np.array(all_magnitudes)
    
    # Calculate statistics
    mean_mag = np.mean(all_magnitudes)
    median_mag = np.median(all_magnitudes)
    min_mag = np.min(all_magnitudes)
    max_mag = np.max(all_magnitudes)
    std_mag = np.std(all_magnitudes)
    
    print("\nFlow magnitude statistics:")
    print(f"Mean: {mean_mag:.4f}")
    print(f"Median: {median_mag:.4f}")
    print(f"Min: {min_mag:.4f}")
    print(f"Max: {max_mag:.4f}")
    print(f"Std: {std_mag:.4f}")
    print(f"Total points: {len(all_magnitudes)}")
    
    # Create histogram
    bins = np.linspace(0, 5, 50)  # Adjust range as needed
    hist, bin_edges = np.histogram(all_magnitudes, bins=bins)
    
    print("\nHistogram (bins 0-5, 50 bins):")
    for i, (count, edge) in enumerate(zip(hist, bin_edges[:-1])):
        if count > 0:
            print(f"{edge:.2f}-{bin_edges[i+1]:.2f}: {count}")

if __name__ == "__main__":
    main()
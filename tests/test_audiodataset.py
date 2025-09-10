#!/usr/bin/env python3
"""
Test script for the AudioDataset class.
"""

import torch
import os
import numpy as np
import soundfile as sf
from audiodataset import AudioDataset, collate_fn
from torch.utils.data import DataLoader


def create_test_audio_files(test_dir, num_files=3):
    """Create some test audio files for testing the dataset."""
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
    
    sample_rate = 22050
    duration = 2.0  # seconds
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    for i in range(num_files):
        # Create a different tone for each file
        frequency = 440 + i * 100  # Different frequencies
        signal = np.sin(2 * np.pi * frequency * t)
        
        # Add some noise
        signal = signal + 0.1 * np.random.randn(len(signal))
        
        # Normalize to [-1, 1]
        signal = signal / np.max(np.abs(signal))
        
        # Save as WAV file
        filename = os.path.join(test_dir, f"test_audio_{i}.wav")
        sf.write(filename, signal, sample_rate)
        print(f"Created test file: {filename}")


def test_audio_dataset():
    """Test the AudioDataset functionality."""
    print("Testing AudioDataset...")
    
    # Create test audio files
    test_dir = "./test_audio_files"
    create_test_audio_files(test_dir, num_files=3)
    
    # Create dataset
    print("Creating AudioDataset...")
    dataset = AudioDataset(
        audio_dir=test_dir,
        sample_rate=22050,
        chunk_size=16384,
        cache_dir="./test_audio_cache",
        min_samples=12000
    )
    
    print(f"Found {len(dataset)} audio chunks from {len(dataset.audio_files)} files")
    
    # Test __getitem__
    print("Testing __getitem__...")
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"Sample audio shape: {sample['audio'].shape}")
        print(f"Sample audio range: [{sample['audio'].min():.3f}, {sample['audio'].max():.3f}]")
        print(f"From file: {sample['file_path']}")
        print(f"Chunk start: {sample['chunk_start']}")
        
        # Test random chunk
        print("Testing random chunk...")
        random_sample = dataset.get_random_chunk()
        print(f"Random sample audio shape: {random_sample['audio'].shape}")
        
        # Test file info
        print("Testing file info...")
        if len(dataset.audio_files) > 0:
            file_info = dataset.get_file_info(0)
            print(f"File info: {file_info}")
    
    # Test DataLoader
    print("Testing DataLoader...")
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)
    
    for batch_idx, batch in enumerate(dataloader):
        print(f"Batch {batch_idx}:")
        print(f"  Audio shape: {batch['audio'].shape}")
        print(f"  File paths: {batch['file_paths']}")
        print(f"  Chunk starts: {batch['chunk_starts']}")
        
        # Just test one batch
        break
    
    print("All tests passed!")
    
    # Cleanup test files (optional)
    # import shutil
    # shutil.rmtree(test_dir)
    # if os.path.exists("./test_audio_cache"):
    #     shutil.rmtree("./test_audio_cache")


if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run the test
    try:
        test_audio_dataset()
        print("\nTest completed successfully!")
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        raise
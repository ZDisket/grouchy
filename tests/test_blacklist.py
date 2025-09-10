#!/usr/bin/env python3
"""
Test script to verify the blacklist functionality in AudioDataset.
"""

import torch
import os
import numpy as np
import soundfile as sf
from audiodataset import AudioDataset


def create_problematic_test_files(test_dir):
    """Create test files including some with less than 12k samples."""
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
    
    sample_rate = 16000
    
    # Create a good file (more than 12k samples)
    duration = 2.0  # seconds = 32000 samples
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    signal = np.sin(2 * np.pi * 440 * t)
    signal = signal / np.max(np.abs(signal))
    filename = os.path.join(test_dir, "good_audio.wav")
    sf.write(filename, signal, sample_rate)
    print(f"Created good test file: {filename} ({len(signal)} samples)")
    
    # Create a bad file (less than 12k samples)
    duration = 0.5  # seconds = 8000 samples
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    signal = np.sin(2 * np.pi * 880 * t)
    signal = signal / np.max(np.abs(signal))
    filename = os.path.join(test_dir, "bad_audio.wav")
    sf.write(filename, signal, sample_rate)
    print(f"Created bad test file: {filename} ({len(signal)} samples)")


def test_blacklist_functionality():
    """Test the blacklist functionality."""
    print("Testing blacklist functionality...")
    
    # Create test audio files
    test_dir = "./test_blacklist_files"
    create_problematic_test_files(test_dir)
    
    # Create dataset
    print("Creating AudioDataset with min_samples=12000...")
    dataset = AudioDataset(
        audio_dir=test_dir,
        sample_rate=16000,
        chunk_size=16384,
        cache_dir="./test_blacklist_cache",
        min_samples=12000
    )
    
    print(f"Found {len(dataset)} audio chunks from {len(dataset.audio_files)} files")
    print(f"Blacklisted files: {len(dataset.blacklist)}")
    
    # Check if the bad file was blacklisted\n    bad_file_path = os.path.join(test_dir, "bad_audio.wav")\n    if bad_file_path in dataset.blacklist:\n        print("PASS: Bad file correctly added to blacklist")\n    else:\n        print("FAIL: Bad file was not added to blacklist")\n        \n    # Check if the good file was not blacklisted\n    good_file_path = os.path.join(test_dir, "good_audio.wav")\n    if good_file_path in dataset.blacklist:\n        print("FAIL: Good file was incorrectly added to blacklist")\n    else:\n        print("PASS: Good file correctly kept (not blacklisted)")\n        \n    # Test loading a chunk\n    if len(dataset) > 0:\n        print("Testing chunk loading...")\n        try:\n            sample = dataset[0]\n            print(f"PASS: Successfully loaded chunk: {sample['audio'].shape}")\n        except Exception as e:\n            print(f"FAIL: Error loading chunk: {e}")\n    else:\n        print("FAIL: No chunks available in dataset")\n    \n    # Create a new dataset instance to test blacklist persistence\n    print("\\nTesting blacklist persistence...")\n    dataset2 = AudioDataset(\n        audio_dir=test_dir,\n        sample_rate=16000,\n        chunk_size=16384,\n        cache_dir="./test_blacklist_cache",\n        min_samples=12000\n    )\n    \n    print(f"Second dataset found {len(dataset2)} audio chunks from {len(dataset2.audio_files)} files")\n    print(f"Second dataset blacklisted files: {len(dataset2.blacklist)}")\n    \n    if bad_file_path in dataset2.blacklist:\n        print("PASS: Blacklist correctly persisted across dataset instances")\n    else:\n        print("FAIL: Blacklist was not persisted across dataset instances")
        
    print("\nTest completed!")


if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run the test
    try:
        test_blacklist_functionality()
    except Exception as e:
        print(f"Test failed with error: {e}")
        raise

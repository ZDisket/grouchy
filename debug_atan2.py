"""
Debug script to investigate NaN loss in training, specifically with atan2 operator.
"""

import torch
import numpy as np
from audiodataset import AudioDataset
from torch.utils.data import DataLoader
from stft_autoencoder import STFTAutoencoder
from stft import TorchSTFT
import traceback

def debug_atan2_issue():
    """Debug the atan2 issue that causes NaN loss."""
    
    print("Creating AudioDataset...")
    # Create dataset pointing to test_dataset folder
    dataset = AudioDataset(
        audio_dir="./test_dataset",
        sample_rate=22050,
        chunk_size=16384,
        cache_dir="./test_dataset_cache",
        min_samples=12000
    )
    
    print(f"Dataset reports length: {len(dataset)}")
    
    # Create a simple collate function for single items
    def single_collate_fn(batch):
        return batch[0]
    
    # Create DataLoader with batch size 1
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=single_collate_fn,
        num_workers=0
    )
    
    # Create STFT module
    stft = TorchSTFT(filter_length=1024, hop_length=256, win_length=1024)
    
    print("\nTesting first few items for atan2 issues...")
    
    # Test first few items
    for i, item in enumerate(dataloader):
        if i >= 5:  # Test just first 5 items
            break
            
        print(f"\n--- Item {i} ---")
        audio = item['audio'].unsqueeze(0)  # Add batch dimension
        print(f"Audio shape: {audio.shape}")
        print(f"Audio min: {audio.min().item():.6f}, max: {audio.max().item():.6f}")
        print(f"Audio contains NaN: {torch.isnan(audio).any().item()}")
        print(f"Audio contains Inf: {torch.isinf(audio).any().item()}")
        
        try:
            # Remove the channel dimension for STFT processing
            audio_squeezed = audio.squeeze(1)  # (batch, time)
            print(f"Audio squeezed shape: {audio_squeezed.shape}")
            
            # Apply STFT
            mag, phase = stft.transform(audio_squeezed)
            print(f"Magnitude shape: {mag.shape}")
            print(f"Phase shape: {phase.shape}")
            print(f"Phase min: {phase.min().item():.6f}, max: {phase.max().item():.6f}")
            print(f"Phase contains NaN: {torch.isnan(phase).any().item()}")
            print(f"Phase contains Inf: {torch.isinf(phase).any().item()}")
            
            # Convert to log magnitude
            log_mag = torch.log(mag + 1e-8)  # Add small epsilon to avoid log(0)
            print(f"Log magnitude min: {log_mag.min().item():.6f}, max: {log_mag.max().item():.6f}")
            print(f"Log magnitude contains NaN: {torch.isnan(log_mag).any().item()}")
            print(f"Log magnitude contains Inf: {torch.isinf(log_mag).any().item()}")
            
            # Get cosine and sine of phase
            cos_phase = torch.cos(phase)
            sin_phase = torch.sin(phase)
            print(f"Cos phase min: {cos_phase.min().item():.6f}, max: {cos_phase.max().item():.6f}")
            print(f"Sin phase min: {sin_phase.min().item():.6f}, max: {sin_phase.max().item():.6f}")
            print(f"Cos phase contains NaN: {torch.isnan(cos_phase).any().item()}")
            print(f"Sin phase contains NaN: {torch.isnan(sin_phase).any().item()}")
            print(f"Cos phase contains Inf: {torch.isinf(cos_phase).any().item()}")
            print(f"Sin phase contains Inf: {torch.isinf(sin_phase).any().item()}")
            
            # Check for zeros in both sin and cos (which would cause atan2 issues)
            cos_zero = (cos_phase.abs() < 1e-12).sum().item()
            sin_zero = (sin_phase.abs() < 1e-12).sum().item()
            both_zero = ((cos_phase.abs() < 1e-12) & (sin_phase.abs() < 1e-12)).sum().item()
            print(f"Number of cos_phase near zero: {cos_zero}")
            print(f"Number of sin_phase near zero: {sin_zero}")
            print(f"Number of both near zero: {both_zero}")
            
            # Test atan2 with the actual values that would be used in the model
            print("Testing atan2(sin_phase, cos_phase)...")
            phase_reconstructed = torch.atan2(sin_phase, cos_phase)
            print(f"Reconstructed phase min: {phase_reconstructed.min().item():.6f}, max: {phase_reconstructed.max().item():.6f}")
            print(f"Reconstructed phase contains NaN: {torch.isnan(phase_reconstructed).any().item()}")
            print(f"Reconstructed phase contains Inf: {torch.isinf(phase_reconstructed).any().item()}")
            
            # Check where NaNs occur
            if torch.isnan(phase_reconstructed).any():
                nan_locations = torch.isnan(phase_reconstructed)
                print(f"NaN locations shape: {nan_locations.shape}")
                print(f"Number of NaN values: {nan_locations.sum().item()}")
                
                # Find the corresponding sin/cos values where NaN occurs
                nan_cos = cos_phase[nan_locations]
                nan_sin = sin_phase[nan_locations]
                print(f"Corresponding cos values at NaN locations: {nan_cos}")
                print(f"Corresponding sin values at NaN locations: {nan_sin}")
            
        except Exception as e:
            print(f"Error processing item {i}: {e}")
            traceback.print_exc()
            continue
    
    print("\nTesting with batch size 16 to see if it's a batching issue...")
    
    # Create DataLoader with batch size 16
    def batch_collate_fn(batch):
        audios = torch.stack([item['audio'] for item in batch])
        return {
            'audio': audios,
            'file_paths': [item['file_path'] for item in batch],
            'chunk_starts': [item['chunk_start'] for item in batch]
        }
    
    batch_dataloader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        collate_fn=batch_collate_fn,
        num_workers=0
    )
    
    for batch_idx, batch in enumerate(batch_dataloader):
        if batch_idx >= 2:  # Test just first 2 batches
            break
            
        print(f"\n--- Batch {batch_idx} ---")
        audio = batch['audio']
        print(f"Audio shape: {audio.shape}")
        print(f"Audio min: {audio.min().item():.6f}, max: {audio.max().item():.6f}")
        print(f"Audio contains NaN: {torch.isnan(audio).any().item()}")
        print(f"Audio contains Inf: {torch.isinf(audio).any().item()}")
        
        try:
            # Remove the channel dimension for STFT processing
            audio_squeezed = audio.squeeze(1)  # (batch, time)
            print(f"Audio squeezed shape: {audio_squeezed.shape}")
            
            # Apply STFT
            mag, phase = stft.transform(audio_squeezed)
            print(f"Magnitude shape: {mag.shape}")
            print(f"Phase shape: {phase.shape}")
            print(f"Phase min: {phase.min().item():.6f}, max: {phase.max().item():.6f}")
            print(f"Phase contains NaN: {torch.isnan(phase).any().item()}")
            print(f"Phase contains Inf: {torch.isinf(phase).any().item()}")
            
            # Convert to log magnitude
            log_mag = torch.log(mag + 1e-8)  # Add small epsilon to avoid log(0)
            print(f"Log magnitude min: {log_mag.min().item():.6f}, max: {log_mag.max().item():.6f}")
            print(f"Log magnitude contains NaN: {torch.isnan(log_mag).any().item()}")
            print(f"Log magnitude contains Inf: {torch.isinf(log_mag).any().item()}")
            
            # Get cosine and sine of phase
            cos_phase = torch.cos(phase)
            sin_phase = torch.sin(phase)
            print(f"Cos phase min: {cos_phase.min().item():.6f}, max: {cos_phase.max().item():.6f}")
            print(f"Sin phase min: {sin_phase.min().item():.6f}, max: {sin_phase.max().item():.6f}")
            print(f"Cos phase contains NaN: {torch.isnan(cos_phase).any().item()}")
            print(f"Sin phase contains NaN: {torch.isnan(sin_phase).any().item()}")
            print(f"Cos phase contains Inf: {torch.isinf(cos_phase).any().item()}")
            print(f"Sin phase contains Inf: {torch.isinf(sin_phase).any().item()}")
            
            # Test atan2 with the actual values that would be used in the model
            print("Testing atan2(sin_phase, cos_phase)...")
            phase_reconstructed = torch.atan2(sin_phase, cos_phase)
            print(f"Reconstructed phase min: {phase_reconstructed.min().item():.6f}, max: {phase_reconstructed.max().item():.6f}")
            print(f"Reconstructed phase contains NaN: {torch.isnan(phase_reconstructed).any().item()}")
            print(f"Reconstructed phase contains Inf: {torch.isinf(phase_reconstructed).any().item()}")
            
        except Exception as e:
            print(f"Error processing batch {batch_idx}: {e}")
            traceback.print_exc()
            continue

if __name__ == "__main__":
    debug_atan2_issue()
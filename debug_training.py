"""
Debug script to investigate NaN loss in training by running actual training steps.
"""

import torch
import numpy as np
from audiodataset import AudioDataset, collate_fn
from torch.utils.data import DataLoader
from stft_autoencoder import STFTAutoencoder
import yaml
import traceback

def debug_training_nan():
    """Debug the NaN loss issue by running actual training steps."""
    
    print("Loading configuration...")
    # Load config
    with open("config_stft_ae_20m_final.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    print("Creating AudioDataset...")
    # Create dataset pointing to test_dataset folder
    dataset = AudioDataset(
        audio_dir="./test_dataset",
        sample_rate=config["dataset"]["sample_rate"],
        chunk_size=config["dataset"]["chunk_size"],
        cache_dir=config["dataset"]["cache_dir"],
        file_extensions=config["dataset"]["file_extensions"],
        normalize=config["dataset"]["normalize"],
        mono=config["dataset"]["mono"],
        min_samples=config["dataset"]["min_samples"]
    )
    
    print(f"Dataset reports length: {len(dataset)}")
    
    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,  # Use False for debugging
        collate_fn=collate_fn,
        num_workers=0,  # Use 0 for Windows compatibility
        pin_memory=False  # Disable for debugging
    )
    
    print("Creating model...")
    # Create model
    model = STFTAutoencoder(
        stft_config=config["model"]["stft_config"],
        channels=config["model"]["channels"],
        strides=config["model"]["strides"],
        kernel_sizes=config["model"]["kernel_sizes"],
        dilations=config["model"]["dilations"],
        activation=config["model"]["activation"],
        norm=config["model"]["norm"],
        num_groups=config["model"]["num_groups"],
        bias=config["model"]["bias"],
        padding_mode=config["model"]["padding_mode"],
        post_add_activation=config["model"]["post_add_activation"]
    )
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Create optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        betas=(config["training"]["adam_b1"], config["training"]["adam_b2"])
    )
    
    # Loss function
    def mse_loss(reconstructed, original):
        return torch.mean((reconstructed - original) ** 2)
    
    print("\nTesting training steps...")
    
    # Set model to training mode
    model.train()
    
    # Test first few training steps
    for step, batch in enumerate(dataloader):
        if step >= 3:  # Test just first 3 steps
            break
            
        print(f"\n--- Training Step {step} ---")
        audio = batch['audio']
        print(f"Input audio shape: {audio.shape}")
        print(f"Input audio min: {audio.min().item():.6f}, max: {audio.max().item():.6f}")
        print(f"Input audio contains NaN: {torch.isnan(audio).any().item()}")
        print(f"Input audio contains Inf: {torch.isinf(audio).any().item()}")
        
        try:
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            print("Running forward pass...")
            reconstructed_audio, latent, stft_components, reconstructed_components = model(audio)
            
            print(f"Reconstructed audio shape: {reconstructed_audio.shape}")
            print(f"Reconstructed audio min: {reconstructed_audio.min().item():.6f}, max: {reconstructed_audio.max().item():.6f}")
            print(f"Reconstructed audio contains NaN: {torch.isnan(reconstructed_audio).any().item()}")
            print(f"Reconstructed audio contains Inf: {torch.isinf(reconstructed_audio).any().item()}")
            
            # Check STFT components
            log_mag, cos_phase, sin_phase = stft_components
            print(f"Original log_mag shape: {log_mag.shape}, min: {log_mag.min().item():.6f}, max: {log_mag.max().item():.6f}")
            print(f"Original cos_phase shape: {cos_phase.shape}, min: {cos_phase.min().item():.6f}, max: {cos_phase.max().item():.6f}")
            print(f"Original sin_phase shape: {sin_phase.shape}, min: {sin_phase.min().item():.6f}, max: {sin_phase.max().item():.6f}")
            print(f"Original log_mag contains NaN: {torch.isnan(log_mag).any().item()}")
            print(f"Original cos_phase contains NaN: {torch.isnan(cos_phase).any().item()}")
            print(f"Original sin_phase contains NaN: {torch.isnan(sin_phase).any().item()}")
            
            # Check reconstructed STFT components
            log_mag_recon, cos_phase_recon, sin_phase_recon = reconstructed_components
            print(f"Reconstructed log_mag shape: {log_mag_recon.shape}, min: {log_mag_recon.min().item():.6f}, max: {log_mag_recon.max().item():.6f}")
            print(f"Reconstructed cos_phase shape: {cos_phase_recon.shape}, min: {cos_phase_recon.min().item():.6f}, max: {cos_phase_recon.max().item():.6f}")
            print(f"Reconstructed sin_phase shape: {sin_phase_recon.shape}, min: {sin_phase_recon.min().item():.6f}, max: {sin_phase_recon.max().item():.6f}")
            print(f"Reconstructed log_mag contains NaN: {torch.isnan(log_mag_recon).any().item()}")
            print(f"Reconstructed cos_phase contains NaN: {torch.isnan(cos_phase_recon).any().item()}")
            print(f"Reconstructed sin_phase contains NaN: {torch.isnan(sin_phase_recon).any().item()}")
            
            # Check for values that might cause atan2 issues
            # Check for extreme values that might cause numerical instability
            cos_extreme = (torch.abs(cos_phase_recon) > 0.999999).sum().item()
            sin_extreme = (torch.abs(sin_phase_recon) > 0.999999).sum().item()
            print(f"Number of extreme cos_phase values: {cos_extreme}")
            print(f"Number of extreme sin_phase values: {sin_extreme}")
            
            # Test unit circle constraint
            phase_magnitude = torch.sqrt(cos_phase_recon**2 + sin_phase_recon**2)
            print(f"Phase magnitude min: {phase_magnitude.min().item():.6f}, max: {phase_magnitude.max().item():.6f}")
            print(f"Phase magnitude contains NaN: {torch.isnan(phase_magnitude).any().item()}")
            print(f"Phase magnitude contains Inf: {torch.isinf(phase_magnitude).any().item()}")
            
            # Test atan2 with reconstructed components (this is where the NaN might occur)
            print("Testing atan2 with reconstructed components...")
            phase_recon = torch.atan2(sin_phase_recon, cos_phase_recon)
            print(f"Reconstructed phase shape: {phase_recon.shape}")
            print(f"Reconstructed phase min: {phase_recon.min().item():.6f}, max: {phase_recon.max().item():.6f}")
            print(f"Reconstructed phase contains NaN: {torch.isnan(phase_recon).any().item()}")
            print(f"Reconstructed phase contains Inf: {torch.isinf(phase_recon).any().item()}")
            
            # Check where NaNs occur
            if torch.isnan(phase_recon).any():
                nan_locations = torch.isnan(phase_recon)
                print(f"NaN locations shape: {nan_locations.shape}")
                print(f"Number of NaN values: {nan_locations.sum().item()}")
                
                # Find the corresponding sin/cos values where NaN occurs
                nan_cos = cos_phase_recon[nan_locations]
                nan_sin = sin_phase_recon[nan_locations]
                print(f"Corresponding cos values at NaN locations: {nan_cos}")
                print(f"Corresponding sin values at NaN locations: {nan_sin}")
                
                # Check if both are zero (which would cause atan2 to be undefined)
                both_zero = (torch.abs(nan_cos) < 1e-12) & (torch.abs(nan_sin) < 1e-12)
                print(f"Number of both sin and cos zero at NaN locations: {both_zero.sum().item()}")
            
            # Compute loss
            print("Computing loss...")
            loss = mse_loss(reconstructed_audio, audio)
            print(f"Loss value: {loss.item():.6f}")
            print(f"Loss contains NaN: {torch.isnan(loss).item()}")
            print(f"Loss contains Inf: {torch.isinf(loss).item()}")
            
            if torch.isnan(loss) or torch.isinf(loss):
                print("ERROR: Loss is NaN or Inf!")
                # Print more details about the inputs to the loss function
                diff = reconstructed_audio - audio
                print(f"Difference min: {diff.min().item():.6f}, max: {diff.max().item():.6f}")
                print(f"Difference contains NaN: {torch.isnan(diff).any().item()}")
                print(f"Difference contains Inf: {torch.isinf(diff).any().item()}")
                continue
            
            # Backward pass
            print("Running backward pass...")
            loss.backward()
            
            # Check gradients for NaN
            print("Checking gradients...")
            has_nan_grad = False
            for name, param in model.named_parameters():
                if param.grad is not None:
                    if torch.isnan(param.grad).any():
                        print(f"NaN gradient found in parameter: {name}")
                        has_nan_grad = True
                    if torch.isinf(param.grad).any():
                        print(f"Inf gradient found in parameter: {name}")
                        has_nan_grad = True
            
            if has_nan_grad:
                print("ERROR: NaN gradients found!")
                continue
            
            # Optimizer step
            print("Running optimizer step...")
            optimizer.step()
            
            print(f"Step {step} completed successfully!")
            
        except Exception as e:
            print(f"Error in training step {step}: {e}")
            traceback.print_exc()
            continue
    
    print("\nTraining debug completed!")

if __name__ == "__main__":
    debug_training_nan()
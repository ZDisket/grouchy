#!/usr/bin/env python3
"""
Script to verify the 20M parameter configuration with large kernels
"""

import torch
import yaml
from stft_autoencoder import STFTAutoencoder

def get_param_num(model):
    """Get the number of parameters in a model."""
    return sum(param.numel() for param in model.parameters())

def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def create_model(config, device):
    """Create STFT autoencoder from configuration."""
    model_config = config['model']
    stft_config = model_config['stft_config']
    
    model = STFTAutoencoder(
        stft_config=stft_config,
        channels=model_config['channels'],
        strides=model_config['strides'],
        kernel_sizes=model_config['kernel_sizes'],
        dilations=model_config['dilations'],
        activation=model_config.get('activation', 'snake'),
        norm=model_config.get('norm', 'group'),
        num_groups=model_config.get('num_groups', 8)
    ).to(device)
    
    return model

def main():
    # Load configuration
    config = load_config('config_stft_ae_20m_large_kernels.yaml')
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    model = create_model(config, device)
    param_count = get_param_num(model)
    param_mb = param_count / 1e6
    
    print(f"Model parameter count: {param_count:,} ({param_mb:.2f}M)")
    
    # Print model configuration
    model_config = config['model']
    print(f"\nModel configuration:")
    print(f"  Channels: {model_config['channels']}")
    print(f"  Strides: {model_config['strides']}")
    print(f"  Kernel sizes: {model_config['kernel_sizes']}")
    print(f"  Number of residual blocks: {len(model_config['channels'])}")
    
    # Test forward pass with a small tensor
    print(f"\nTesting forward pass...")
    dummy_input = torch.randn(1, 1, 16384).to(device)  # 1 second of audio at 16kHz
    try:
        with torch.no_grad():
            reconstructed_audio, latent, stft_components, reconstructed_components = model(dummy_input)
        print(f"  Input shape: {dummy_input.shape}")
        print(f"  Reconstructed shape: {reconstructed_audio.shape}")
        print(f"  Latent shape: {latent.shape}")
        print("Forward pass successful!")
    except Exception as e:
        print(f"Error in forward pass: {e}")

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Script to fine-tune configuration for exactly ~20M parameters with 3 residual blocks
"""

import torch
from stft_autoencoder import STFTAutoencoder

def get_param_num(model):
    """Get the number of parameters in a model."""
    return sum(param.numel() for param in model.parameters())

def test_config(stft_config, channels, strides, kernel_sizes, dilations):
    """Test a configuration and return parameter count."""
    try:
        model = STFTAutoencoder(
            stft_config=stft_config,
            channels=channels,
            strides=strides,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            activation="snake",
            norm="group",
            num_groups=8
        )
        param_count = get_param_num(model)
        return param_count, model
    except Exception as e:
        print(f"Error with config: {e}")
        return 0, None

def main():
    # Base STFT config
    stft_config = {
        "n_fft": 1024,
        "hop_length": 256,
        "win_length": 1024
    }
    
    # Calculate input/output channels (3 * n_bins)
    n_bins = stft_config["n_fft"] // 2 + 1
    io_channels = 3 * n_bins
    print(f"Input/Output channels: {io_channels}")
    
    # Test configurations with 3 residual blocks, fine-tuning for ~20M parameters
    configs = [
        # 3 blocks with adjusted channel sizes to get closer to 20M
        {
            "name": "3 blocks - tuned 6",
            "channels": [128, 208, 128],
            "strides": [2, 2, 2],
            "kernel_sizes": [3, 3, 3],
            "dilations": [1, 1, 1]
        },
        {
            "name": "3 blocks - tuned 7",
            "channels": [136, 200, 136],
            "strides": [2, 2, 2],
            "kernel_sizes": [3, 3, 3],
            "dilations": [1, 1, 1]
        },
        {
            "name": "3 blocks - tuned 8",
            "channels": [144, 192, 144],
            "strides": [2, 2, 2],
            "kernel_sizes": [3, 3, 3],
            "dilations": [1, 1, 1]
        },
        {
            "name": "3 blocks - tuned 9",
            "channels": [152, 184, 152],
            "strides": [2, 2, 2],
            "kernel_sizes": [3, 3, 3],
            "dilations": [1, 1, 1]
        },
        {
            "name": "3 blocks - tuned 10",
            "channels": [160, 176, 160],
            "strides": [2, 2, 2],
            "kernel_sizes": [3, 3, 3],
            "dilations": [1, 1, 1]
        },
    ]
    
    print("\nTesting 3-block configurations (closer to 20M):")
    print("-" * 70)
    
    results = []
    for config in configs:
        param_count, model = test_config(
            stft_config,
            config["channels"],
            config["strides"],
            config["kernel_sizes"],
            config["dilations"]
        )
        
        if param_count > 0:
            param_mb = param_count / 1e6
            print(f"{config['name']:<25} | {param_count:>10,} params | {param_mb:>6.2f}M")
            results.append((config, param_count, param_mb))
        else:
            print(f"{config['name']:<25} | Failed to create model")
    
    # Find configurations closest to 20M parameters
    print("\n" + "=" * 70)
    print("3-block configurations closest to 20M parameters:")
    print("=" * 70)
    
    # Sort by distance from 20M
    target_params = 20e6
    results.sort(key=lambda x: abs(x[1] - target_params))
    
    for config, param_count, param_mb in results:
        diff = abs(param_count - target_params)
        diff_mb = diff / 1e6
        print(f"{config['name']:<25} | {param_count:>10,} params | {param_mb:>6.2f}M | {diff_mb:>5.2f}M away")

if __name__ == "__main__":
    main()
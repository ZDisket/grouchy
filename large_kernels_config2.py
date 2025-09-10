#!/usr/bin/env python3
"""
Script to test configurations with larger kernels but smaller channels to target 20M parameters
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
    
    # Test configurations with larger kernels but smaller channels
    configs = [
        # 2 blocks with larger kernels but smaller channels
        {
            "name": "2 blocks - large kernels 1",
            "channels": [96, 192],
            "strides": [2, 2],
            "kernel_sizes": [7, 7],
            "dilations": [1, 1]
        },
        {
            "name": "2 blocks - large kernels 2",
            "channels": [88, 176],
            "strides": [2, 2],
            "kernel_sizes": [9, 9],
            "dilations": [1, 1]
        },
        {
            "name": "2 blocks - large kernels 3",
            "channels": [80, 160],
            "strides": [2, 2],
            "kernel_sizes": [11, 11],
            "dilations": [1, 1]
        },
        # 3 blocks with larger kernels but smaller channels
        {
            "name": "3 blocks - large kernels 1",
            "channels": [96, 192, 96],
            "strides": [2, 2, 2],
            "kernel_sizes": [7, 7, 7],
            "dilations": [1, 1, 1]
        },
        {
            "name": "3 blocks - large kernels 2",
            "channels": [88, 176, 88],
            "strides": [2, 2, 2],
            "kernel_sizes": [9, 9, 9],
            "dilations": [1, 1, 1]
        },
        # 2 blocks with medium kernels and adjusted channels
        {
            "name": "2 blocks - medium kernels 1",
            "channels": [112, 224],
            "strides": [2, 2],
            "kernel_sizes": [5, 5],
            "dilations": [1, 1]
        },
        {
            "name": "2 blocks - medium kernels 2",
            "channels": [104, 208],
            "strides": [2, 2],
            "kernel_sizes": [7, 7],
            "dilations": [1, 1]
        },
        # 3 blocks with medium kernels and adjusted channels
        {
            "name": "3 blocks - medium kernels 1",
            "channels": [112, 224, 112],
            "strides": [2, 2, 2],
            "kernel_sizes": [5, 5, 5],
            "dilations": [1, 1, 1]
        },
        # 2 blocks with dilated convolutions
        {
            "name": "2 blocks - dilated 1",
            "channels": [128, 256],
            "strides": [2, 2],
            "kernel_sizes": [5, 5],
            "dilations": [2, 2]
        },
        {
            "name": "2 blocks - dilated 2",
            "channels": [112, 224],
            "strides": [2, 2],
            "kernel_sizes": [5, 5],
            "dilations": [3, 3]
        },
    ]
    
    print("\nTesting configurations with larger kernels and smaller channels:")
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
            print(f"{config['name']:<35} | {param_count:>10,} params | {param_mb:>6.2f}M")
            results.append((config, param_count, param_mb))
        else:
            print(f"{config['name']:<35} | Failed to create model")
    
    # Find configurations closest to 20M parameters
    print("\n" + "=" * 70)
    print("Configurations closest to 20M parameters:")
    print("=" * 70)
    
    # Sort by distance from 20M
    target_params = 20e6
    results.sort(key=lambda x: abs(x[1] - target_params))
    
    for config, param_count, param_mb in results[:5]:
        diff = abs(param_count - target_params)
        diff_mb = diff / 1e6
        print(f"{config['name']:<35} | {param_count:>10,} params | {param_mb:>6.2f}M | {diff_mb:>5.2f}M away")
        
    # Also show some configurations that are a bit under 20M but have good kernel sizes
    print("\n" + "=" * 70)
    print("Configurations under 20M with good kernel sizes:")
    print("=" * 70)
    
    under_20m = [r for r in results if r[1] < target_params]
    under_20m.sort(key=lambda x: (abs(x[1] - target_params), -max(x[0]['kernel_sizes'])))  # Sort by closeness and then by largest kernel
    
    for config, param_count, param_mb in under_20m[:5]:
        diff = abs(param_count - target_params)
        diff_mb = diff / 1e6
        print(f"{config['name']:<35} | {param_count:>10,} params | {param_mb:>6.2f}M | {diff_mb:>5.2f}M away")

if __name__ == "__main__":
    main()
import torch
from models_ae import Autoencoder1D

def test_autoencoder_with_lists():
    print("Testing Autoencoder1D with 2-element lists for kernel sizes and dilations...")
    
    # Test with 2-element lists for kernel sizes and dilations
    ae = Autoencoder1D(
        in_channels=1,
        channels=[1, 16, 32, 64],
        strides=[2, 2, 2],
        kernel_sizes=[[3, 5], [5, 7], [7, 9]],  # 2-element lists
        dilations=[[1, 2], [2, 3], [1, 1]],     # 2-element lists
        activation="snake",
        norm="none"
    )
    
    x = torch.randn(2, 1, 256)
    y, z = ae(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Latent shape: {z.shape}")
    print("Autoencoder with 2-element lists test passed!\n")

def test_autoencoder_with_single_values():
    print("Testing Autoencoder1D with single values for kernel sizes and dilations...")
    
    # Test with single values for kernel sizes and dilations (original behavior)
    ae = Autoencoder1D(
        in_channels=1,
        channels=[1, 16, 32, 64],
        strides=[2, 2, 2],
        kernel_sizes=[3, 5, 7],  # Single values
        dilations=[1, 2, 1],     # Single values
        activation="snake",
        norm="none"
    )
    
    x = torch.randn(2, 1, 256)
    y, z = ae(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Latent shape: {z.shape}")
    print("Autoencoder with single values test passed!\n")

if __name__ == "__main__":
    test_autoencoder_with_single_values()
    test_autoencoder_with_lists()
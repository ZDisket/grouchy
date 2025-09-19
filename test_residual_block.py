import torch
import torch.nn as nn
from models_ae import ResidualBlock1D

def test_residual_block():
    # Test with single values
    print("Testing ResidualBlock1D with single values...")
    block1 = ResidualBlock1D(
        in_channels=64,
        out_channels=128,
        kernel_size=3,
        stride=2,
        dilation=1,
        padding=None
    )
    
    x1 = torch.randn(2, 64, 32)
    y1 = block1(x1)
    print(f"Input shape: {x1.shape}")
    print(f"Output shape: {y1.shape}")
    print("Single values test passed!\n")
    
    # Test with 2-element lists
    print("Testing ResidualBlock1D with 2-element lists...")
    block2 = ResidualBlock1D(
        in_channels=64,
        out_channels=128,
        kernel_size=[3, 5],
        stride=2,
        dilation=[1, 2],
        padding=[1, 2]
    )
    
    x2 = torch.randn(2, 64, 32)
    y2 = block2(x2)
    print(f"Input shape: {x2.shape}")
    print(f"Output shape: {y2.shape}")
    print("2-element lists test passed!\n")
    
    # Test with mixed single values and None padding
    print("Testing ResidualBlock1D with mixed parameters...")
    block3 = ResidualBlock1D(
        in_channels=64,
        out_channels=128,
        kernel_size=[3, 5],
        stride=1,
        dilation=[1, 2],
        padding=None  # Should compute "same" padding for each conv layer
    )
    
    x3 = torch.randn(2, 64, 32)
    y3 = block3(x3)
    print(f"Input shape: {x3.shape}")
    print(f"Output shape: {y3.shape}")
    print("Mixed parameters test passed!\n")

if __name__ == "__main__":
    test_residual_block()
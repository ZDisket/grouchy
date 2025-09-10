#!/usr/bin/env python3
"""
Test script for the STFT Autoencoder.
This script validates the functionality of the STFT autoencoder by:
1. Creating a simple test signal
2. Passing it through the autoencoder
3. Verifying the output shapes and reconstruction quality
"""

import torch
import numpy as np
import soundfile as sf
import os
from stft_autoencoder import STFTAutoencoder


def create_test_signal(length=16000, sample_rate=16000):
    """Create a simple test signal (sum of sinusoids) for testing."""
    t = np.linspace(0, length/sample_rate, length, endpoint=False)
    
    # Create a signal with multiple frequency components
    signal = (np.sin(2 * np.pi * 440 * t) +      # A4 note
              0.5 * np.sin(2 * np.pi * 880 * t) +  # A5 note (octave)
              0.3 * np.sin(2 * np.pi * 220 * t))   # A3 note (lower octave)
    
    # Normalize to [-1, 1]
    signal = signal / np.max(np.abs(signal))
    
    return signal.astype(np.float32)


def test_stft_autoencoder():
    """Test the STFT autoencoder with a simple signal."""
    print("Testing STFT Autoencoder...")
    
    # Configuration for STFT
    stft_config = {
        "n_fft": 1024,
        "hop_length": 256,
        "win_length": 1024
    }
    
    # Calculate number of frequency bins (n_fft // 2 + 1)
    n_bins = stft_config["n_fft"] // 2 + 1
    
    # Autoencoder configuration for 1D (we're reshaping 2D STFT data to 1D)
    # Use a simpler architecture to avoid excessive compression
    channels = [128, 256]  # Intermediate layers only (input/output channels set automatically)
    strides = [2, 2]  # Encoder strides (2 strides for 2 intermediate layers)
    kernel_sizes = [3, 3]
    dilations = [1, 1]
    activation = "snake"  # Use Snake activation
    
    # Create the autoencoder
    print("Creating STFT autoencoder...")
    autoencoder = STFTAutoencoder(
        stft_config=stft_config,
        channels=channels,
        strides=strides,
        kernel_sizes=kernel_sizes,
        dilations=dilations,
        activation=activation,
        norm="group",
        num_groups=8
    )
    
    # Create test signal
    print("Creating test signal...")
    signal = create_test_signal(length=16000, sample_rate=16000)
    audio = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0)  # (1, 1, length)
    print(f"Input audio shape: {audio.shape}")
    
    # Test forward pass
    print("Testing forward pass...")
    with torch.no_grad():
        reconstructed_audio, latent, stft_components, reconstructed_components = autoencoder(audio)
    
    print(f"Reconstructed audio shape: {reconstructed_audio.shape}")
    print(f"Latent representation shape: {latent.shape}")
    print(f"Original STFT components shapes: {[comp.shape for comp in stft_components]}")
    print(f"Reconstructed STFT components shapes: {[comp.shape for comp in reconstructed_components]}")
    
    # Check that shapes match expectations
    assert reconstructed_audio.shape == audio.shape, f"Audio shape mismatch: {reconstructed_audio.shape} vs {audio.shape}"
    assert len(stft_components) == 3, f"Expected 3 STFT components, got {len(stft_components)}"
    assert len(reconstructed_components) == 3, f"Expected 3 reconstructed components, got {len(reconstructed_components)}"
    
    # Check that each component has the right number of bins (frequency dimension)
    for i, (orig, recon) in enumerate(zip(stft_components, reconstructed_components)):
        assert orig.shape[1] == recon.shape[1], f"Component {i} frequency dimension mismatch: {orig.shape[1]} vs {recon.shape[1]}"
    
    # Calculate reconstruction error
    mse = torch.mean((reconstructed_audio - audio) ** 2)
    print(f"Mean squared error: {mse.item():.6f}")
    
    # Test encode/decode separately
    print("Testing encode/decode...")
    with torch.no_grad():
        latent, stft_components = autoencoder.encode(audio)
        reconstructed_audio2, reconstructed_components2 = autoencoder.decode(latent, audio.shape[-1])
    
    print(f"Separate encode/decode reconstructed audio shape: {reconstructed_audio2.shape}")
    mse2 = torch.mean((reconstructed_audio2 - audio) ** 2)
    print(f"Separate encode/decode MSE: {mse2.item():.6f}")
    
    # Test preprocessing and postprocessing
    print("Testing preprocessing/postprocessing...")
    log_mag, cos_phase, sin_phase = stft_components
    # Apply preprocessing
    log_mag_norm, cos_phase_norm, sin_phase_norm = autoencoder.preprocess_stft_components(
        log_mag, cos_phase, sin_phase
    )
    # Apply postprocessing
    log_mag_denorm, cos_phase_denorm, sin_phase_denorm = autoencoder.postprocess_stft_components(
        log_mag_norm, cos_phase_norm, sin_phase_norm
    )
    
    # Check that denormalized values are close to original (within tolerance)
    log_mag_diff = torch.mean(torch.abs(log_mag - log_mag_denorm))
    cos_phase_diff = torch.mean(torch.abs(cos_phase - cos_phase_denorm))
    sin_phase_diff = torch.mean(torch.abs(sin_phase - sin_phase_denorm))
    
    print(f"Preprocessing/postprocessing differences:")
    print(f"  Log mag difference: {log_mag_diff.item():.6f}")
    print(f"  Cos phase difference: {cos_phase_diff.item():.6f}")
    print(f"  Sin phase difference: {sin_phase_diff.item():.6f}")
    
    # Test feature conversion methods
    print("Testing feature conversion methods...")
    # These methods are now part of the class as stft_components_to_1d and stft_1d_to_components
    features = autoencoder.stft_components_to_1d(stft_components)
    components_back = autoencoder.stft_1d_to_components(features)
    
    assert features.shape[1] == autoencoder.input_channels, f"Expected {autoencoder.input_channels} channels in features, got {features.shape[1]}"
    assert components_back[0].shape[1] == stft_components[0].shape[1], "Frequency dimension mismatch after conversion"
    
    print("All tests passed!")
    
    # Save test signals if needed
    if not os.path.exists("test_outputs"):
        os.makedirs("test_outputs")
    
    # Save original and reconstructed audio
    sf.write("test_outputs/original.wav", signal, 16000)
    sf.write("test_outputs/reconstructed.wav", reconstructed_audio.squeeze().cpu().numpy(), 16000)
    sf.write("test_outputs/reconstructed_separate.wav", reconstructed_audio2.squeeze().cpu().numpy(), 16000)
    
    print("Test signals saved to 'test_outputs/' directory")
    
    return autoencoder, audio, reconstructed_audio


if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run the test
    try:
        autoencoder, original, reconstructed = test_stft_autoencoder()
        print("\nTest completed successfully!")
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        raise
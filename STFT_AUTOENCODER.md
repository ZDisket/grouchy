# STFT Autoencoder

This is an implementation of an STFT autoencoder that processes audio signals by converting them to STFT representations (log-magnitude, cosine phase, and sine phase) and then reconstructing them.

## Features

- Converts audio to STFT components (log-magnitude, cosine phase, sine phase)
- Uses a 1D autoencoder architecture by reshaping the frequency and channel dimensions
- Reconstructs audio from the processed STFT components
- Includes preprocessing and postprocessing methods for STFT data
- Uses Snake activation function by default for better performance with periodic data
- Automatically handles input/output channel sizes based on STFT configuration

## Architecture

The autoencoder works as follows:

1. **Input**: Audio signal (batch, 1, time)
2. **STFT Transform**: Convert to log-magnitude, cosine phase, and sine phase components
3. **Reshaping**: Reshape to 1D format (batch, 3 * n_bins, time_frames)
4. **Autoencoder**: Process with 1D autoencoder using Snake activation
5. **Reshaping**: Reshape back to component format
6. **Inverse STFT**: Convert back to audio

## Usage

```python
from stft_autoencoder import STFTAutoencoder

# Configuration for STFT
stft_config = {
    "n_fft": 1024,
    "hop_length": 256,
    "win_length": 1024
}

# Create autoencoder (input/output channels are automatically set)
autoencoder = STFTAutoencoder(
    stft_config=stft_config,
    channels=[128, 256, 512, 256, 128],  # Intermediate layers only
    strides=[2, 2, 2, 2, 2],
    kernel_sizes=[3, 3, 3, 3, 3],
    dilations=[1, 1, 1, 1, 1],
    activation="snake"  # Snake activation (default)
)

# Process audio
reconstructed_audio, latent, stft_components, reconstructed_components = autoencoder(audio)
```

## Preprocessing and Postprocessing

The autoencoder includes preprocessing and postprocessing methods for STFT components:

```python
# Preprocess STFT components for better training stability
log_mag_processed, cos_phase_processed, sin_phase_processed = autoencoder.preprocess_stft_components(
    log_mag, cos_phase, sin_phase
)

# Postprocess to restore original ranges
log_mag_final, cos_phase_final, sin_phase_final = autoencoder.postprocess_stft_components(
    log_mag_processed, cos_phase_processed, sin_phase_processed
)
```

Note: The current implementation does not apply normalization to log-magnitude components, but clips phase components to [-1, 1] for safety.

## Testing

Run the test script to validate the implementation:

```bash
python test_stft_autoencoder.py
```

This will create a test signal, pass it through the autoencoder, and verify that the output shapes are correct.
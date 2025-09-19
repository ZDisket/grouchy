# STFT Autoencoder Configuration

This directory contains the YAML configuration file for the STFT autoencoder at 16kHz.

## Configuration File

`config_stft_ae_16khz.yaml` contains all parameters for:

1. **Model Configuration**
   - STFT parameters (n_fft, hop_length, win_length)
   - Autoencoder architecture (channels, strides, kernel_sizes, etc.)
   - Activation functions and normalization settings

2. **Dataset Configuration**
   - Audio preprocessing parameters (sample_rate, chunk_size)
   - File handling options (extensions, caching)
   - Audio processing settings (mono, normalize)

3. **Training Configuration**
   - Training hyperparameters (batch_size, learning_rate, epochs)
   - Loss function weights
   - Data loading settings
   - Checkpointing and logging configuration
   - Hardware settings (GPU configuration)

4. **Paths**
   - Directory paths for audio files, checkpoints, outputs, and logs

## Usage

```python
import yaml

# Load configuration
with open('config_stft_ae_16khz.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Access configuration sections
model_config = config['model']
dataset_config = config['dataset']
training_config = config['training']
```

## Validation

Use `load_config.py` to validate the configuration:

```bash
python load_config.py
```

This script will:
- Load the YAML configuration
- Validate all required parameters
- Print a summary of the configuration
- Report any errors or warnings

## Customization

To customize the configuration for your specific use case:

1. **Model Architecture**: Modify the `channels`, `strides`, `kernel_sizes` parameters
2. **STFT Settings**: Adjust `n_fft`, `hop_length`, `win_length` for different time-frequency resolution
3. **Training Parameters**: Change `batch_size`, `learning_rate`, `num_epochs` based on your requirements
4. **Dataset Settings**: Update `sample_rate`, `chunk_size` for different audio characteristics
5. **Paths**: Modify directory paths to match your system setup

## Parameters Explanation

### Model
- `stft_config`: STFT transform parameters
  - `n_fft`: FFT size (1024 = ~64ms at 16kHz)
  - `hop_length`: Hop length between frames (256 = 16ms)
  - `win_length`: Window length (1024)
- `channels`: List of channel sizes for each layer (must start and end with 3*n_bins)
- `strides`: Downsampling factors for each layer
- `activation`: Activation function ("snake", "relu", "leaky_relu", etc.)

### Dataset
- `sample_rate`: Target sample rate (16000 Hz)
- `chunk_size`: Audio chunk size in samples (16384 ≈ 1.024 seconds)
- `mono`: Convert stereo to mono
- `normalize`: Normalize audio to [-1, 1]

### Training
- `batch_size`: Number of samples per batch
- `learning_rate`: Optimizer learning rate
- `lr_warmup_steps`: Linear learning rate warmup over N steps (0 to disable)
- `num_epochs`: Number of training epochs
- `fp16_run`: Use mixed precision training
- `discriminator_lr_multiplier`: Multiplier for discriminator learning rate (disc_lr = gen_lr * multiplier)
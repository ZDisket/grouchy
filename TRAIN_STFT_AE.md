# STFT Autoencoder Training Script

This is a clean, dedicated training script for the STFT autoencoder without any GAN components. It focuses purely on reconstruction and STFT component losses.

## Features

- Pure autoencoder training (no GAN components)
- Support for YAML configuration files
- Mixed precision training
- TensorBoard logging
- Checkpoint management (regular and best model saving)
- Validation with audio sample logging
- Multi-GPU ready (can be extended)
- Proper loss weighting and scheduling

## Usage

```bash
python train_stft_ae.py \
    --config config_stft_ae_16khz.yaml \
    --train_audio_dir /path/to/training/audio \
    --val_audio_dir /path/to/validation/audio
```

## Arguments

- `--config` (required): Path to YAML configuration file
- `--train_audio_dir` (required): Path to directory with training audio files
- `--val_audio_dir` (required): Path to directory with validation audio files
- `--checkpoint_path` (optional): Path to checkpoint to resume training from

## Configuration

The training script uses a comprehensive YAML configuration file with the following sections:

### Model Configuration
Defines the STFT autoencoder architecture:
```yaml
model:
  stft_config:
    n_fft: 1024
    hop_length: 256
    win_length: 1024
  channels: [128, 256, 512, 256, 128]
  strides: [2, 2, 2, 2, 2]
  kernel_sizes: [3, 3, 3, 3, 3]
  dilations: [1, 1, 1, 1, 1]
  activation: "snake"
  norm: "group"
  num_groups: 8
```

### Dataset Configuration
Controls audio loading and preprocessing:
```yaml
dataset:
  sample_rate: 16000
  chunk_size: 16384
  mono: true
  normalize: true
  file_extensions: [".wav", ".mp3", ".flac"]
  cache_dir: "./audio_cache"
```

### Training Configuration
Defines training hyperparameters and behavior:
```yaml
training:
  batch_size: 16
  num_epochs: 100
  learning_rate: 0.0002
  adam_b1: 0.8
  adam_b2: 0.99
  lr_decay: 0.999
  fp16_run: true
  bf16_run: false
  gradient_clip: 4.0
  num_workers: 4
  shuffle: true
  pin_memory: true
  log_interval: 100
  checkpoint_interval: 5000
  validation_interval: 1000
  save_best_only: true
  loss:
    recon_weight: 1.0
    log_mag_weight: 0.1
    cos_phase_weight: 0.1
    sin_phase_weight: 0.1
```

**Precision Options:**
- `fp16_run`: Enable FP16 mixed precision training with gradient scaling
- `bf16_run`: Enable BF16 mixed precision training (mutually exclusive with fp16_run, takes precedence if both are true)
- `gradient_clip`: Gradient clipping value (set to 0.0 to disable)
  checkpoint_interval: 5000
  validation_interval: 1000
  save_best_only: true
  loss:
    recon_weight: 1.0
    log_mag_weight: 0.1
    cos_phase_weight: 0.1
    sin_phase_weight: 0.1
```

### Paths Configuration
Specifies directory paths:
```yaml
paths:
  checkpoint_dir: "./checkpoints"
  log_dir: "./logs"
```

### Validation Configuration
Controls validation behavior:
```yaml
validation:
  batch_size: 4
  num_workers: 2
```

## Training Process

The training script performs the following steps:

1. **Initialization**:
   - Load configuration from YAML file
   - Create STFT autoencoder model
   - Set up optimizer and scheduler
   - Initialize datasets and data loaders

2. **Training Loop**:
   - For each epoch:
     - For each batch:
       - Forward pass through autoencoder
       - Compute multiple losses:
         - Audio reconstruction loss (MSE)
         - Log magnitude component loss (MSE)
         - Cosine phase component loss (MSE)
         - Sine phase component loss (MSE)
       - Backward pass and optimization step
       - Logging to stdout and TensorBoard
       - Checkpoint saving at intervals
       - Validation at intervals

3. **Loss Computation**:
   The total loss is a weighted sum of component losses:
   ```
   total_loss = recon_weight * recon_loss +
                log_mag_weight * log_mag_loss +
                cos_phase_weight * cos_phase_loss +
                sin_phase_weight * sin_phase_loss
   ```

4. **Validation**:
   - Computes validation losses on held-out data
   - Logs original and reconstructed audio samples to TensorBoard
   - Saves best model based on validation loss

## Checkpoint Management

The script saves two types of checkpoints:
- **Regular checkpoints**: Saved at specified intervals (`checkpoint_interval`)
- **Best model**: Saved when validation loss improves (if `save_best_only` is true)

Checkpoint filenames:
- `ae_XXXXXXXX`: Regular checkpoints with step number
- `ae_best`: Best model based on validation loss
- `ae_final`: Final model after training completion

## TensorBoard Logging

The script logs the following to TensorBoard:
- Training losses (total, reconstruction, component-wise)
- Validation losses
- Learning rate
- Audio samples (ground truth and reconstructed)
- Pre-clip gradient norms (when gradient clipping is enabled)

To view logs:
```bash
tensorboard --logdir ./logs
```

## Extending the Script

The script is designed to be easily extensible:
- Add new loss functions in the `compute_losses` function
- Modify the model architecture in the YAML config
- Add new metrics or logging functionality
- Extend for multi-GPU training with DistributedDataParallel
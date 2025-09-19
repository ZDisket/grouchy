# STFT Autoencoder with GAN Training

This repository contains an enhanced version of the STFT Autoencoder training script that supports Generative Adversarial Network (GAN) training in addition to standard autoencoder training.

## Features

- **Standard Autoencoder Training**: Traditional reconstruction-based training with MSE and STFT losses
- **GAN Training**: Adversarial training with Multi-Period and Multi-Scale discriminators
- **Generator Pretraining**: Configurable number of pretraining steps before enabling adversarial training
- **Mixed Precision Training**: Support for both FP16 and BF16 training
- **Squeeze-and-Excitation Blocks**: Optional attention mechanisms in discriminators
- **Comprehensive Logging**: TensorBoard logging for all loss components

## Configuration

The training script supports two main configuration files:

1. `config_stft_ae_20m.yaml` - Standard autoencoder training (default)
2. `config_stft_ae_20m_gan.yaml` - GAN-based training with discriminators

### Key GAN Configuration Options

```yaml
training:
  # Adversarial training parameters
  use_adversarial: true       # Enable adversarial training
  pretrain_steps: 10000       # Number of steps to pretrain generator before adversarial training
  pretrain_reset: false       # Reset generator optimizer when switching to adversarial training
  use_se_blocks: false        # Enable Squeeze-and-Excitation blocks in discriminators
  feature_matching_weight: 2.0 # Weight for feature matching loss
  gen_s_weight: 1.0           # Weight for multi-scale generator loss
  gen_f_weight: 1.0           # Weight for multi-period generator loss
  disc_loss_weight: 1.0       # Weight for discriminator loss
```

## Usage

### Standard Autoencoder Training

```bash
python train_stft_ae.py --config config_stft_ae_20m.yaml --train_audio_dir ./train --val_audio_dir ./val
```

### GAN Training

```bash
python train_stft_ae.py --config config_stft_ae_20m_gan.yaml --train_audio_dir ./train --val_audio_dir ./val
```

## Training Process

### Pretraining Phase

When GAN training is enabled, the script first pretrains the generator for a configurable number of steps (`pretrain_steps`) using only reconstruction losses. This helps stabilize the initial training before introducing the adversarial components.

### Generator Optimizer Reset

If the `pretrain_reset` option is enabled, the generator's optimizer state will be reset when transitioning from pretraining to adversarial training. This can be useful when the learning dynamics change significantly between the two phases.

### Adversarial Training Phase

After pretraining, the script alternates between:

1. **Generator Update**: Updates the generator with combined reconstruction and adversarial losses
2. **Discriminator Update**: Updates the discriminators with real and generated samples

## Architecture

### Generator

The generator is an STFT Autoencoder that:
- Encodes audio signals to STFT representations
- Processes the frequency domain representation through a neural network
- Decodes back to audio signals using inverse STFT

### Discriminators

Two types of discriminators are used:

1. **Multi-Period Discriminator (MPD)**: Evaluates audio signals in the time domain at different periods
2. **Multi-Scale Discriminator (MSD)**: Evaluates audio signals at different resolutions

Both discriminator types support optional Squeeze-and-Excitation attention blocks.
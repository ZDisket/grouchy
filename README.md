# STFT Autoencoder Training

This folder contains all the necessary files for training the STFT autoencoder model.

## Files

- `stft_autoencoder.py` - Main STFT autoencoder implementation
- `audiodataset.py` - Audio dataset class for loading and preprocessing audio files
- `train_stft_ae.py` - Training script for the autoencoder
- `models_ae.py` - Autoencoder building blocks
- `stft.py` - STFT utilities
- `env.py` - Environment utilities
- `utils.py` - Utility functions
- `config_stft_ae_16khz.yaml` - Configuration file for 16kHz audio

## Documentation

- `STFT_AUTOENCODER.md` - Documentation for the STFT autoencoder
- `AUDIODATASET.md` - Documentation for the audio dataset
- `TRAIN_STFT_AE.md` - Documentation for the training script
- `CONFIGURATION.md` - Documentation for the configuration system

## Test Files

- `test_stft_autoencoder.py` - Test script for the STFT autoencoder
- `test_audiodataset.py` - Test script for the audio dataset
- `test_new_train_script.py` - Test script for the training script

## Requirements

- Python 3.7+
- PyTorch 1.9+
- torchaudio
- tensorboard
- PyYAML
- numpy
- soundfile

Install requirements with:
```bash
pip install -r requirements.txt
```

## Usage

Train the autoencoder:
```bash
python train_stft_ae.py \
    --config config_stft_ae_16khz.yaml \
    --train_audio_dir /path/to/training/audio \
    --val_audio_dir /path/to/validation/audio
```

Test the components:
```bash
python test_stft_autoencoder.py
python test_audiodataset.py
python test_new_train_script.py
```
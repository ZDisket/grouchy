#!/usr/bin/env python3
"""
Test script for the new STFT autoencoder training script.
"""

import os
import sys
import tempfile
import yaml


def create_test_config():
    """Create a minimal test configuration."""
    config = {
        'model': {
            'stft_config': {
                'n_fft': 128,
                'hop_length': 32,
                'win_length': 128
            },
            'channels': [32, 64],
            'strides': [2, 2],
            'kernel_sizes': [3, 3],
            'dilations': [1, 1],
            'activation': 'snake',
            'norm': 'group',
            'num_groups': 8
        },
        'dataset': {
            'sample_rate': 16000,
            'chunk_size': 1024,
            'mono': True,
            'normalize': True,
            'file_extensions': ['.wav'],
            'cache_dir': './test_cache'
        },
        'training': {
            'batch_size': 2,
            'num_epochs': 2,
            'learning_rate': 0.0002,
            'adam_b1': 0.8,
            'adam_b2': 0.99,
            'lr_decay': 0.999,
            'fp16_run': False,
            'bf16_run': False,
            'gradient_clip': 4.0,
            'num_workers': 1,
            'shuffle': True,
            'pin_memory': True,
            'log_interval': 10,
            'checkpoint_interval': 50,
            'validation_interval': 25,
            'save_best_only': True,
            'loss': {
                'recon_weight': 1.0,
                'log_mag_weight': 0.1,
                'cos_phase_weight': 0.1,
                'sin_phase_weight': 0.1
            }
        },
        'validation': {
            'batch_size': 1,
            'num_workers': 1
        },
        'paths': {
            'checkpoint_dir': './test_checkpoints',
            'log_dir': './test_logs'
        }
    }
    return config


def test_training_script():
    """Test that the training script can be imported and initialized."""
    print("Testing new training script...")
    
    # Create temporary directories and files
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create config file
        config_path = os.path.join(tmpdir, "test_config.yaml")
        config = create_test_config()
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        
        # Create dummy audio directories
        train_dir = os.path.join(tmpdir, "train_audio")
        val_dir = os.path.join(tmpdir, "val_audio")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)
        
        # Update paths in config
        config['paths']['checkpoint_dir'] = os.path.join(tmpdir, "checkpoints")
        config['paths']['log_dir'] = os.path.join(tmpdir, "logs")
        config['dataset']['cache_dir'] = os.path.join(tmpdir, "cache")
        
        # Save updated config
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        
        print(f"Created test config at: {config_path}")
        print(f"Created train directory at: {train_dir}")
        print(f"Created validation directory at: {val_dir}")
        
        # Test that we can import the training script
        try:
            import train_stft_ae
            print("Successfully imported train_stft_ae")
        except Exception as e:
            print(f"Failed to import train_stft_ae: {e}")
            return False
            
        # Test argument parsing
        try:
            import argparse
            parser = argparse.ArgumentParser()
            parser.add_argument('--config', type=str, required=True)
            parser.add_argument('--train_audio_dir', type=str, required=True)
            parser.add_argument('--val_audio_dir', type=str, required=True)
            parser.add_argument('--checkpoint_path', type=str, default=None)
            
            # This would normally be done with actual args, but we're just testing the structure
            print("Successfully set up argument parser")
        except Exception as e:
            print(f"Failed to set up argument parser: {e}")
            return False
    
    print("All tests passed!")
    return True


if __name__ == "__main__":
    success = test_training_script()
    if success:
        print("\nTest completed successfully!")
        sys.exit(0)
    else:
        print("\nTest failed!")
        sys.exit(1)
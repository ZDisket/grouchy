#!/usr/bin/env python3
"""
STFT Autoencoder Inference Script

This script performs inference using a trained STFT autoencoder model.
It takes a checkpoint file, processes all audio files in an input folder,
and saves the reconstructed audio to an output folder.
"""

import os
import argparse
import glob
import torch
import torchaudio
import yaml
import math
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np

from stft_autoencoder import STFTAutoencoder
from utils import load_checkpoint

torch.backends.cudnn.benchmark = False


def is_silent_batch(x, threshold=1e-6):
    """Detect silent samples in a batch based on energy threshold.

    Args:
        x (torch.Tensor): Audio batch of shape (batch_size, channels, time)
        threshold (float): Energy threshold below which samples are considered silent

    Returns:
        torch.Tensor: Boolean tensor of shape (batch_size,) indicating silent samples
    """
    # Compute energy for each sample in the batch
    energy = torch.mean(x ** 2, dim=(1, 2))  # Mean over channels and time
    return energy < threshold


def load_config_from_checkpoint(checkpoint_path):
    """Load model configuration from checkpoint path by finding corresponding config file."""
    # Look for config file in the same directory or parent directory
    checkpoint_dir = os.path.dirname(checkpoint_path)
    
    # Look for config files with common names
    config_patterns = [
        os.path.join(checkpoint_dir, "config.yaml"),
        os.path.join(checkpoint_dir, "config.yml"),
        os.path.join(os.path.dirname(checkpoint_dir), "config.yaml"),
        os.path.join(os.path.dirname(checkpoint_dir), "config.yml"),
    ]
    
    for pattern in config_patterns:
        if os.path.exists(pattern):
            with open(pattern, 'r') as f:
                return yaml.safe_load(f)
    
    # If no config found in standard locations, try to extract from checkpoint name or parent dirs
    parent_dir = os.path.dirname(checkpoint_dir)
    for pattern in glob.glob(os.path.join(parent_dir, "config_*.yaml")) + glob.glob(os.path.join(parent_dir, "config_*.yml")):
        if "config_stft" in pattern.lower() or "config" in os.path.basename(pattern).lower():
            with open(pattern, 'r') as f:
                return yaml.safe_load(f)
    
    raise FileNotFoundError(f"Could not find config file for checkpoint {checkpoint_path}. "
                           f"Expected it in checkpoint directory or parent directory.")


def process_audio_in_chunks(model, full_waveform, chunk_size, batch_size=8, hop_size=None,
                            window_type='hann', device=None, autocast=False, pad_end=True):
    """
    Process a mono audio tensor of shape (1, 1, L) with chunked inference and overlap-add.

    Args:
        model: callable; returns (recon, latent) when given (B, 1, T) float tensor in [-1, 1] or similar
        full_waveform: float tensor shaped (1, 1, L), mono only
        chunk_size: int, number of samples per chunk
        batch_size: int, max batch size for inference
        hop_size: int or None; if None, defaults to chunk_size // 2
        window_type: 'hann', 'hamming', or None; window applied to chunks before OLA
        device: torch.device or str; if None, infer from model params or tensor
        autocast: bool; if True, use autocast during forward
        pad_end: bool; if True, zero-pad tail so the last chunk is full length

    Returns:
        reconstructed_full: tensor (1, 1, L_out) ≈ original length L (trimmed if padded)
        all_latents: list of latent tensors (concatenated per batch)
    """
    assert full_waveform.dim() == 3 and full_waveform.size(0) == 1 and full_waveform.size(1) == 1, \
        "full_waveform must be shape (1, 1, L)"
    L = full_waveform.size(-1)
    if hop_size is None:
        hop_size = chunk_size // 2
    hop_size = int(hop_size)
    assert chunk_size > 0 and hop_size > 0 and hop_size <= chunk_size

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = full_waveform.device
    full_waveform = full_waveform.to(device)

    # Build analysis/synthesis window
    if window_type is None:
        win = torch.ones(chunk_size, device=device)
    elif window_type.lower() == 'hann':
        win = torch.hann_window(chunk_size, periodic=True, device=device)
    elif window_type.lower() == 'hamming':
        win = torch.hamming_window(chunk_size, periodic=True, device=device)
    else:
        raise ValueError("window_type must be 'hann', 'hamming', or None")
    win = win.view(1, 1, -1)

    # Compute frame indices
    if pad_end:
        n_frames = 1 + max(0, math.ceil((L - chunk_size) / hop_size))
        total_len = (n_frames - 1) * hop_size + chunk_size
        pad_needed = max(0, total_len - L)
        if pad_needed > 0:
            full_waveform = F.pad(full_waveform, (0, pad_needed))
        L_proc = full_waveform.size(-1)
    else:
        if L < chunk_size:
            # Force one frame with padding to chunk_size
            pad_needed = chunk_size - L
            full_waveform = F.pad(full_waveform, (0, pad_needed))
            L_proc = chunk_size
            n_frames = 1
        else:
            n_frames = 1 + (L - chunk_size) // hop_size
            L_proc = (n_frames - 1) * hop_size + chunk_size  # last covered sample

    # Prepare output buffers
    out_len = L_proc
    acc = torch.zeros(1, 1, out_len, device=device)
    weight = torch.zeros(1, 1, out_len, device=device)

    # Batch through frames
    starts = [i * hop_size for i in range(n_frames)]
    all_latents = []

    model_was_training = False
    model.eval()

    with torch.no_grad():
        i = 0
        while i < n_frames:
            j = min(i + batch_size, n_frames)
            batch_starts = starts[i:j]

            # Build the batch of input chunks
            batch_chunks = []
            for s in batch_starts:
                chunk = full_waveform[:, :, s:s + chunk_size]
                if chunk.size(-1) < chunk_size:
                    # tail safety (shouldn’t happen with pad_end=True, but keep robust)
                    chunk = F.pad(chunk, (0, chunk_size - chunk.size(-1)))
                batch_chunks.append(chunk)
            batch_in = torch.cat(batch_chunks, dim=0)  # (B, 1, chunk_size)

            # Optional input windowing to smooth boundaries (analysis window)
            batch_in_win = batch_in * win

            # Inference
            if autocast:
                from torch.cuda.amp import autocast as amp_autocast
                with amp_autocast():
                    # TransAudio returns (recon, latent, stft_components, recon_components)
                    recon, latent, stft_components, recon_components = model(batch_in_win)
            else:
                # TransAudio returns (recon, latent, stft_components, recon_components)
                recon, latent, stft_components, recon_components = model(batch_in_win)

            # Ensure recon length matches chunk_size
            if recon.size(-1) != chunk_size:
                if recon.size(-1) > chunk_size:
                    recon = recon[..., :chunk_size]
                else:
                    recon = F.pad(recon, (0, chunk_size - recon.size(-1)))

            # Synthesis window
            recon = recon * win

            # Overlap-add into accumulator
            for b, s in enumerate(batch_starts):
                acc[:, :, s:s + chunk_size] += recon[b:b+1]
                weight[:, :, s:s + chunk_size] += win

            # Collect latents if available (TransAudio returns None for latent, but keep for consistency)
            try:
                if isinstance(latent, torch.Tensor):
                    all_latents.append(latent.detach().cpu())
            except:
                pass

            i = j

    # Window compensation to avoid gain changes
    eps = 1e-8
    reconstructed = acc / torch.clamp(weight, min=eps)

    # Trim any padding to original L if pad_end=True
    if pad_end and reconstructed.size(-1) > L:
        reconstructed = reconstructed[..., :L]

    if model_was_training:
        model.train()

    # Latent concatenation best-effort
    try:
        if all_latents:
            latents = torch.cat([x for x in all_latents if isinstance(x, torch.Tensor)], dim=0)
        else:
            latents = None
    except:
        latents = None

    return reconstructed, latents


def get_audio_files(input_folder, extensions=None):
    """Get all audio files from input folder."""
    if extensions is None:
        extensions = ['.wav', '.mp3', '.flac', '.aac', '.m4a', '.ogg', '.aiff', '.aif']
    
    audio_files = []
    for ext in extensions:
        pattern = os.path.join(input_folder, '**', f'*{ext}')
        audio_files.extend(glob.glob(pattern, recursive=True))
    
    return sorted(audio_files)


def pad_audio_to_chunk(audio, chunk_size, sample_rate):
    """Pad audio to be compatible with model chunk requirements."""
    audio_length = audio.shape[-1]
    
    # If audio is shorter than chunk size, pad it
    if audio_length < chunk_size:
        padding = chunk_size - audio_length
        audio = torch.nn.functional.pad(audio, (0, padding))
        print(f"Audio was shorter than chunk size {chunk_size}, padded to {chunk_size} samples")
    elif audio_length > chunk_size:
        # For longer audio, we can process it in chunks or truncate
        # For this inference, we'll take the first chunk
        audio = audio[:, :chunk_size]
        print(f"Audio was longer than chunk size {chunk_size}, taking first {chunk_size} samples")

    return audio


import torch
import torchaudio


def process_audio_file(model, audio_path, target_sample_rate, device, transaudio_model=None, transaudio_sample_rate=None, transaudio_chunk_size=None):
    """
    Processes a single audio file by feeding the entire waveform to the STFT autoencoder model,
    and optionally through the TransAudio model if provided.

    Args:
        model: The STFT autoencoder model.
        audio_path (str): Path to the input audio file.
        target_sample_rate (int): The sample rate the STFT autoencoder expects.
        device (torch.device): The device (CPU or CUDA) to run the model on.
        transaudio_model: The TransAudio model (optional).
        transaudio_sample_rate (int): The sample rate the TransAudio model expects.
        transaudio_chunk_size (int): The chunk size for TransAudio processing (optional).

    Returns:
        If transaudio_model is not None:
        - reconstructed_pre (torch.Tensor): The reconstructed audio waveform from STFT autoencoder.
        - reconstructed_post (torch.Tensor): The reconstructed audio waveform after TransAudio refinement.
        - original_length (int): The length of the original audio.
        - is_silent (bool): Whether the audio is silent (True if silent, False otherwise)
        
        If transaudio_model is None:
        - reconstructed (torch.Tensor): The reconstructed audio waveform from STFT autoencoder.
        - processed_length (int): The length of the waveform after resampling.
        - is_silent (bool): Whether the audio is silent (True if silent, False otherwise)
    """
    # Load audio
    waveform, sample_rate = torchaudio.load(audio_path)

    # Convert to mono if needed
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    # Resample if the original sample rate doesn't match the target
    if sample_rate != target_sample_rate:
        resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=target_sample_rate)
        waveform = resampler(waveform)

    # Check if the audio is silent before processing with the model
    # Add batch dimension for the silent check
    waveform_for_check = waveform.unsqueeze(0)  # Shape: (1, channels, time)
    if is_silent_batch(waveform_for_check):
        # Return zeros tensor with same shape as input and indicate it's silent
        if transaudio_model is not None:
            return torch.zeros_like(waveform), torch.zeros_like(waveform), waveform.shape[-1], True
        else:
            return torch.zeros_like(waveform), waveform.shape[-1], True

    # Capture the length of the waveform that will be fed to the model
    original_length = waveform.shape[-1]

    # Add a batch dimension and move the tensor to the target device
    waveform = waveform.unsqueeze(0).to(device)

    # Process the entire waveform through the STFT autoencoder model without gradient calculation
    with torch.no_grad():
        reconstructed_audio, latent, _, _ = model(waveform)

    # Remove the batch dimension and move the tensor back to the CPU
    reconstructed_pre = reconstructed_audio.squeeze(0).cpu()

    # Trim the output to match the input length. This is a safeguard in case
    # the model architecture (e.g., convolutions) produces a slightly longer output.
    if reconstructed_pre.shape[-1] > original_length:
        reconstructed_pre = reconstructed_pre[:, :original_length]

    # If transaudio_model is provided, process the reconstructed audio through it
    if transaudio_model is not None:
        # Resample the STFT autoencoder output to match TransAudio input sample rate
        if transaudio_sample_rate != target_sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=target_sample_rate,
                new_freq=transaudio_sample_rate
            )
            # Process the reconstructed audio at the original length
            resampled_audio = resampler(reconstructed_pre)
            # Add batch dimension for TransAudio processing
            transaudio_input = resampled_audio.unsqueeze(0).to(device)
        else:
            transaudio_input = reconstructed_pre.unsqueeze(0).to(device)

        transaud_post_len = transaudio_input.shape[-1]
        # Use chunked processing for TransAudio model with overlap-add
        # Get chunk size from configuration if available, default to a reasonable value
        if transaudio_chunk_size is None:
            # Default chunk size - can be made configurable
            chunk_size = 88200  # Default: 2 seconds at 44.1kHz
        else:
            chunk_size = transaudio_chunk_size
            
        # Process through TransAudio using chunked processing with overlap-add
        refined_audio, _ = process_audio_in_chunks(
            transaudio_model, 
            transaudio_input, 
            chunk_size=chunk_size, 
            batch_size=8, 
            device=device
        )

        # Move the result back to CPU
        reconstructed_post = refined_audio.squeeze(0).cpu()

        # Ensure post-refiner audio matches the original length
        if reconstructed_post.shape[-1] > transaud_post_len:
            reconstructed_post = reconstructed_post[:, :transaud_post_len]
        elif reconstructed_post.shape[-1] < transaud_post_len:
            # Pad with zeros if shorter
            padding = transaud_post_len - reconstructed_post.shape[-1]
            reconstructed_post = torch.nn.functional.pad(reconstructed_post, (0, padding))

        return reconstructed_pre, reconstructed_post, original_length, False

    # Otherwise return just the STFT autoencoder result
    return reconstructed_pre, original_length, False


def main():
    parser = argparse.ArgumentParser(description='STFT Autoencoder Inference')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint file')
    parser.add_argument('--input_folder', type=str, required=True,
                        help='Path to folder containing input audio files')
    parser.add_argument('--output_folder', type=str, required=True,
                        help='Path to folder for saving reconstructed audio files')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config file (if not found automatically)')
    parser.add_argument('--sample_rate', type=int, default=22050,
                        help='Target sample rate for processing (default: 22050)')
    parser.add_argument('--chunk_size', type=int, default=88200,
                        help='Chunk size for processing (default: 88200 = 4 seconds at 22050 Hz)')
    parser.add_argument('--extensions', type=str, nargs='+', 
                        default=['.wav', '.mp3', '.flac', '.aac', '.m4a', '.ogg'],
                        help='Audio file extensions to process')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to run inference on')
    parser.add_argument('--output_sample_rate', type=int, default=None,
                        help='Output sample rate for saved files (default: same as input sample rate)')
    parser.add_argument('--transaudio_checkpoint', type=str, default=None,
                        help='Path to TransAudio model checkpoint file (optional)')
    parser.add_argument('--transaudio_config', type=str, default=None,
                        help='Path to TransAudio config file (optional)')
    parser.add_argument('--transaudio_chunk_size', type=int, default=None,
                        help='Chunk size for TransAudio processing (optional, defaults to config value or 88200)')
    
    args = parser.parse_args()
    
    print(f"Loading model from checkpoint: {args.checkpoint}")
    print(f"Processing audio from: {args.input_folder}")
    print(f"Saving results to: {args.output_folder}")
    
    # Create output folder if it doesn't exist
    os.makedirs(args.output_folder, exist_ok=True)
    
    # Load model configuration
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        # Try to find config file automatically
        config = load_config_from_checkpoint(args.checkpoint)
    
    # Extract model configuration
    model_config = config['model']
    stft_config = model_config['stft_config']
    
    # Determine device
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Create model
    print("Creating model...")
    model = STFTAutoencoder(
        stft_config=stft_config,
        channels=model_config['channels'],
        strides=model_config['strides'],
        kernel_sizes=model_config['kernel_sizes'],
        dilations=model_config['dilations'],
        activation=model_config.get('activation', 'snake'),
        norm=model_config.get('norm', 'group'),
        num_groups=model_config.get('num_groups', 8)
    ).to(device)
    
    # Load checkpoint
    print("Loading checkpoint...")
    checkpoint_dict = load_checkpoint(args.checkpoint, device)
    model.load_state_dict(checkpoint_dict['model'])
    model.eval()
    
    print("Model loaded successfully!")
    
    # Load TransAudio model if specified
    transaudio_model = None
    transaudio_config = None
    if args.transaudio_checkpoint:
        print(f"Loading TransAudio model from checkpoint: {args.transaudio_checkpoint}")
        if args.transaudio_config and os.path.exists(args.transaudio_config):
            with open(args.transaudio_config, 'r') as f:
                transaudio_config = yaml.safe_load(f)
        else:
            # Try to find config file automatically
            transaudio_config = load_config_from_checkpoint(args.transaudio_checkpoint)
        
        # Extract model configuration
        transaudio_model_config = transaudio_config['model']
        transaudio_stft_config = transaudio_model_config['stft_config']
        transaudio_unet_config = transaudio_model_config.get('unet_config', {})
        
        # Create TransAudio model
        print("Creating TransAudio model...")
        from trans_audio import TransAudio
        transaudio_model = TransAudio(
            stft_config=transaudio_stft_config,
            unet_config=transaudio_unet_config
        ).to(device)
        
        # Load TransAudio checkpoint
        print("Loading TransAudio checkpoint...")
        transaudio_checkpoint_dict = load_checkpoint(args.transaudio_checkpoint, device)
        transaudio_model.load_state_dict(transaudio_checkpoint_dict['model'])
        transaudio_model.eval()
        
        print("TransAudio model loaded successfully!")
        
        # Get TransAudio sample rate (default 44.1KHz)
        transaudio_sample_rate = transaudio_config['dataset']['sample_rate']
        print(f"TransAudio model expects sample rate: {transaudio_sample_rate} Hz")
        
        # Get TransAudio chunk size if not provided
        if args.transaudio_chunk_size is None:
            # Try to get chunk size from dataset config, default to 88200 if not found
            transaudio_chunk_size = transaudio_config['dataset'].get('chunk_size', 88200)
        else:
            transaudio_chunk_size = args.transaudio_chunk_size
        print(f"TransAudio chunk size: {transaudio_chunk_size}")
    else:
        # Set default values when not using TransAudio
        transaudio_sample_rate = None
        transaudio_chunk_size = None
    
    # Get audio files to process
    audio_files = get_audio_files(args.input_folder, args.extensions)
    print(f"Found {len(audio_files)} audio files to process")
    
    if len(audio_files) == 0:
        print("No audio files found. Check your input folder and file extensions.")
        return
    
    # Process each audio file
    for audio_path in tqdm(audio_files, desc="Processing audio files"):
        try:
            # Create output filename
            base_name = os.path.splitext(os.path.basename(audio_path))[0]
            output_path = os.path.join(args.output_folder, f"{base_name}.wav")
            
            # Skip if output file already exists
            if os.path.exists(output_path):
                continue
            
            # Process the audio file
            if transaudio_model is not None:
                # Process with both models
                reconstructed_pre, reconstructed_post, original_length, is_silent = process_audio_file(
                    model, audio_path, args.sample_rate, device, transaudio_model, transaudio_sample_rate, transaudio_chunk_size
                )
                
                # Skip saving if the audio is silent
                if is_silent:
                    print(f"Skipping silent file: {audio_path}")
                    continue
                
                # Determine the sample rate for saving
                save_sample_rate = args.output_sample_rate if args.output_sample_rate is not None else transaudio_sample_rate
                
                # The pre-refiner output is from STFT autoencoder at args.sample_rate
                # If we need to save at a different rate, resample it
                if args.output_sample_rate is not None and args.output_sample_rate != args.sample_rate:
                    resampler = torchaudio.transforms.Resample(
                        orig_freq=args.sample_rate,
                        new_freq=args.output_sample_rate
                    )
                    reconstructed_pre = resampler(reconstructed_pre)
                
                # Save pre-refiner audio
                base_name = os.path.splitext(os.path.basename(audio_path))[0]
                output_path_pre = os.path.join(args.output_folder, f"{base_name}_pre.wav")
                torchaudio.save(output_path_pre, reconstructed_pre, save_sample_rate)
                
                # The reconstructed_post audio is at transaudio_sample_rate
                # If we need to save at a different rate, resample it
                if args.output_sample_rate is not None and args.output_sample_rate != transaudio_sample_rate:
                    resampler = torchaudio.transforms.Resample(
                        orig_freq=transaudio_sample_rate,
                        new_freq=args.output_sample_rate
                    )
                    reconstructed_post = resampler(reconstructed_post)
                
                # Save post-refiner audio with the determined save_sample_rate
                output_path_post = os.path.join(args.output_folder, f"{base_name}_post.wav")
                torchaudio.save(output_path_post, reconstructed_post, save_sample_rate)
            else:
                # Process with only STFT autoencoder model
                reconstructed, original_length, is_silent = process_audio_file(
                    model, audio_path, args.sample_rate, device
                )
                
                # Skip saving if the audio is silent
                if is_silent:
                    print(f"Skipping silent file: {audio_path}")
                    continue
                
                # Determine the sample rate for saving
                save_sample_rate = args.output_sample_rate if args.output_sample_rate is not None else args.sample_rate
                
                # Resample if needed
                if args.output_sample_rate is not None and args.output_sample_rate != args.sample_rate:
                    resampler = torchaudio.transforms.Resample(
                        orig_freq=args.sample_rate,
                        new_freq=args.output_sample_rate
                    )
                    reconstructed = resampler(reconstructed)
                
                # Save reconstructed audio
                torchaudio.save(output_path, reconstructed, save_sample_rate)
            
        except Exception as e:
            print(f"Error processing {audio_path}: {str(e)}")
            continue
    
    print(f"Inference completed! Reconstructed audio files saved to: {args.output_folder}")


if __name__ == "__main__":
    main()
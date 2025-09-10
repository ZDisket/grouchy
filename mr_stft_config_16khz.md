# MR-STFT Loss Configuration for 16kHz Audio
# This configuration provides appropriate parameters for 16kHz audio sampling rate

training:
  # ... other training parameters ...
  
  # MR-STFT Loss Configuration for 16kHz audio
  use_mr_stft_loss: true
  mr_stft_loss_weight: 0.1  # Start with a small weight to prevent dominance
  
  # STFT parameters appropriate for 16kHz audio
  # Nyquist frequency is 8kHz, so these FFT sizes provide good coverage:
  # 512 FFT -> ~31.25 Hz resolution
  # 256 FFT -> ~62.5 Hz resolution  
  # 128 FFT -> ~125 Hz resolution
  # 64 FFT  -> ~250 Hz resolution
  mr_stft_n_ffts: [512, 256, 128, 64]
  mr_stft_hop_sizes: [128, 64, 32, 16]    # 25% overlap for each FFT size
  mr_stft_win_sizes: [512, 256, 128, 64]  # Match FFT sizes for standard windows
  
  # Use Charbonnier loss for better robustness to outliers
  mr_stft_use_charbonnier: true
  mr_stft_charbonnier_eps: 1e-6
  
  # ... other training parameters ...

# Alternative configuration with even smaller FFT sizes for more focus on temporal details
# mr_stft_n_ffts: [256, 128, 64, 32]
# mr_stft_hop_sizes: [64, 32, 16, 8]
# mr_stft_win_sizes: [256, 128, 64, 32]

# Alternative configuration with more frequency resolution
# mr_stft_n_ffts: [1024, 512, 256, 128]
# mr_stft_hop_sizes: [256, 128, 64, 32]
# mr_stft_win_sizes: [1024, 512, 256, 128]
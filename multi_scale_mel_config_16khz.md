# Multi-Scale Mel Loss Configuration for 16kHz Audio
# This configuration provides appropriate parameters for 16kHz audio sampling rate

training:
  # ... other training parameters ...
  
  # Multi-Scale Mel Loss Configuration for 16kHz audio
  use_multi_scale_mel_loss: true
  mel_loss_weight: 10.0  # Standard weight for mel loss
  
  # Multi-scale mel parameters for 16kHz audio
  # Window lengths from 2ms to 64ms duration
  multi_scale_mel_win_lengths: [32, 64, 128, 256, 512, 1024]
  # Corresponding mel bands - increasing with window length
  multi_scale_mel_n_mels: [5, 10, 20, 40, 80, 160]
  # Hop divisor for 25% overlap
  multi_scale_mel_hop_divisor: 4
  # L1 loss for stability
  multi_scale_mel_loss_mode: "l1"
  
  # Additional mel parameters
  multi_scale_mel_log_eps: 1e-5
  multi_scale_mel_f_min: 0.0
  multi_scale_mel_f_max: 8000.0  # Nyquist for 16kHz audio
  multi_scale_mel_power: 1.0     # Magnitude (not power) spectrograms
  multi_scale_mel_log_mel: true  # Log scale for perceptual quality
  multi_scale_mel_scale: "htk"   # Standard mel scale
  multi_scale_mel_norm: null     # No normalization
  multi_scale_mel_clamp_min: null # No clamping
  
  # ... other training parameters ...

# Alternative configuration with fewer scales for faster training
# multi_scale_mel_win_lengths: [64, 128, 256, 512]
# multi_scale_mel_n_mels: [10, 20, 40, 80]

# Alternative configuration with more emphasis on fine details
# multi_scale_mel_win_lengths: [16, 32, 64, 128, 256, 512, 1024]
# multi_scale_mel_n_mels: [3, 5, 10, 20, 40, 80, 160]
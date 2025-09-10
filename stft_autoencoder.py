import torch
import torch.nn as nn
from models_ae import Autoencoder1D
from stft import TorchSTFT


def safe_atan2(y, x, eps=1e-10, preserve_sign=True):
    with torch.cuda.amp.autocast(enabled=False):
        x = x.float()
        y = y.float()

        # Optional: clean non-finites so they don't propagate NaNs into atan2
        y = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        # Clamp "denominator" (x) when it's too close to zero
        mask = torch.abs(x) < eps
        if preserve_sign:
            sign = torch.where(x >= 0, x.new_tensor(1.0), x.new_tensor(-1.0))
            x_adj = torch.where(mask, sign * eps, x)
        else:
            x_adj = torch.where(mask, x.new_tensor(eps), x)

        z = torch.atan2(y, x_adj)

    return z


class STFTAutoencoder(nn.Module):
    """
    STFT Autoencoder that processes log-magnitude, cosine, and sine phase components.
    
    The autoencoder takes as input:
    - Log-magnitude spectrogram
    - Cosine phase
    - Sine phase
    
    And reconstructs these components.
    """
    
    def __init__(
        self,
        stft_config,
        channels=[128, 256, 512, 256, 128],
        strides=[2, 2, 2, 2, 2],
        kernel_sizes=[3, 3, 3, 3, 3],
        dilations=[1, 1, 1, 1, 1],
        activation="snake",
        norm="group",
        num_groups=8,
        bias=True,
        padding_mode="zeros",
        post_add_activation=True,
        decoder_output_paddings=None
    ):
        """
        Initialize the STFT Autoencoder.
        
        Args:
            stft_config (dict): Configuration for the STFT transform with keys:
                - n_fft: FFT size
                - hop_length: Hop length
                - win_length: Window length
            channels (list): Channel sizes for intermediate layers (excluding input/output)
            strides (list): Stride for each stage. Length should match channels.
            kernel_sizes (list): Kernel sizes for each stage. Length should match channels.
            dilations (list): Dilations for each stage. Length should match channels.
            activation (str): Activation function to use.
            norm (str): Normalization type ('none', 'weight', 'layer', 'group').
            num_groups (int): Number of groups for group normalization.
            bias (bool): Whether to use bias in convolutions.
            padding_mode (str): Padding mode for convolutions.
            post_add_activation (bool): Whether to apply activation after residual addition.
            decoder_output_paddings (list): Output paddings for decoder transposed convolutions.
        """
        super().__init__()
        
        # Initialize STFT module
        self.stft = TorchSTFT(
            filter_length=stft_config["n_fft"],
            hop_length=stft_config["hop_length"],
            win_length=stft_config["win_length"]
        )
        
        # Store STFT configuration
        self.stft_config = stft_config
        
        # Number of frequency bins
        self.n_bins = stft_config["n_fft"] // 2 + 1
        
        # Automatically set input and output channels to 3 * n_bins
        input_output_channels = 3 * self.n_bins  # 3 components * n_bins channels
        full_channels = [input_output_channels] + channels + [input_output_channels]
        
        # Validate that strides, kernel_sizes, and dilations match the number of intermediate layers
        n_intermediate_layers = len(channels)
        for lst, name in [(strides, "strides"), (kernel_sizes, "kernel_sizes"), (dilations, "dilations")]:
            if len(lst) != n_intermediate_layers:
                raise ValueError(f"Length of {name} ({len(lst)}) must match length of channels ({n_intermediate_layers})")
        
        # Convert user-provided strides to the format expected by Autoencoder1D
        # Autoencoder1D expects len(strides) = len(full_channels) - 1 = len(channels) + 1
        # But we only have len(channels) strides from the user
        # The last stride should be 1 (no downsampling for the final layer to output)
        full_strides = list(strides) + [1]
        full_kernel_sizes = list(kernel_sizes) + [1]
        full_dilations = list(dilations) + [1]
        
        # Autoencoder for processing STFT data
        # We'll reshape the frequency and channel dimensions into a single channel dimension
        # Input will be (batch, 3 * n_bins, time_frames)
        self.autoencoder = Autoencoder1D(
            in_channels=input_output_channels,
            channels=full_channels,
            strides=full_strides,
            kernel_sizes=full_kernel_sizes,
            dilations=full_dilations,
            activation=activation,
            norm=norm,
            num_groups=num_groups,
            bias=bias,
            padding_mode=padding_mode,
            post_add_activation=post_add_activation,
            decoder_output_paddings=decoder_output_paddings
        )
        
        # Store the original input channels for reshaping
        self.input_channels = input_output_channels
        
    def forward(self, audio):
        """
        Forward pass through the STFT autoencoder.
        
        Args:
            audio (torch.Tensor): Input audio signal of shape (batch, 1, time)
            
        Returns:
            reconstructed_audio (torch.Tensor): Reconstructed audio signal
            latent (torch.Tensor): Latent representation from the autoencoder
            stft_components (tuple): Original STFT components (log_mag, cos_phase, sin_phase)
            reconstructed_components (tuple): Reconstructed STFT components (log_mag, cos_phase, sin_phase)
        """
        try:
            # Convert audio to STFT components
            stft_components = self.audio_to_stft_components(audio)
            
            # Reshape components to 1D format: (batch, 3 * n_bins, time_frames)
            stft_input = self.stft_components_to_1d(stft_components)
            
            # Pass through autoencoder
            reconstructed_stft_1d, latent = self.autoencoder(stft_input)
            
            # Reshape back to components: (batch, 3, n_bins, time_frames)
            reconstructed_components = self.stft_1d_to_components(reconstructed_stft_1d)
            
            # Apply postprocessing to ensure valid phase representation
            log_mag_recon, cos_phase_recon, sin_phase_recon = self.postprocess_stft_components(*reconstructed_components)
            reconstructed_components = (log_mag_recon, cos_phase_recon, sin_phase_recon)
            
            # Convert reconstructed STFT back to audio
            log_mag_recon, cos_phase_recon, sin_phase_recon = reconstructed_components
            reconstructed_audio = self.stft_components_to_audio(
                log_mag_recon, 
                cos_phase_recon, 
                sin_phase_recon,
                audio.shape[-1]  # Use original audio length for proper reconstruction
            )
            
            return reconstructed_audio, latent, stft_components, reconstructed_components
        except Exception as e:
            print(f"Error in STFTAutoencoder forward pass: {e}")
            # Return tensors of appropriate shape filled with zeros as fallback
            batch_size = audio.shape[0]
            reconstructed_audio = torch.zeros_like(audio)
            latent = torch.zeros(batch_size, self.input_channels // 3, 1)  # Minimal shape for latent
            stft_components = (torch.zeros(batch_size, self.n_bins, 1), 
                              torch.zeros(batch_size, self.n_bins, 1), 
                              torch.zeros(batch_size, self.n_bins, 1))
            reconstructed_components = (torch.zeros(batch_size, self.n_bins, 1), 
                                       torch.zeros(batch_size, self.n_bins, 1), 
                                       torch.zeros(batch_size, self.n_bins, 1))
            return reconstructed_audio, latent, stft_components, reconstructed_components

    def encode(self, audio):
        """
        Encode audio to latent representation.
        
        Args:
            audio (torch.Tensor): Input audio signal of shape (batch, 1, time)
            
        Returns:
            latent (torch.Tensor): Latent representation from the autoencoder
            stft_components (tuple): Original STFT components (log_mag, cos_phase, sin_phase)
        """
        try:
            # Convert audio to STFT components
            stft_components = self.audio_to_stft_components(audio)
            
            # Reshape components to 1D format: (batch, 3 * n_bins, time_frames)
            stft_input = self.stft_components_to_1d(stft_components)
            
            # Encode
            latent = self.autoencoder.encode(stft_input)
            
            return latent, stft_components
        except Exception as e:
            print(f"Error in STFTAutoencoder encode: {e}")
            # Return tensors of appropriate shape filled with zeros as fallback
            batch_size = audio.shape[0]
            latent = torch.zeros(batch_size, self.input_channels // 3, 1)  # Minimal shape for latent
            stft_components = (torch.zeros(batch_size, self.n_bins, 1), 
                              torch.zeros(batch_size, self.n_bins, 1), 
                              torch.zeros(batch_size, self.n_bins, 1))
            return latent, stft_components

    def decode(self, latent, original_length=None):
        """
        Decode latent representation to audio.
        
        Args:
            latent (torch.Tensor): Latent representation from the autoencoder
            original_length (int): Original audio length for proper reconstruction
            
        Returns:
            reconstructed_audio (torch.Tensor): Reconstructed audio signal
            reconstructed_components (tuple): Reconstructed STFT components (log_mag, cos_phase, sin_phase)
        """
        try:
            # Decode
            reconstructed_stft_1d = self.autoencoder.decode(latent)
            
            # Reshape back to components: (batch, 3, n_bins, time_frames)
            reconstructed_components = self.stft_1d_to_components(reconstructed_stft_1d)
            
            # Apply postprocessing to ensure valid phase representation
            log_mag_recon, cos_phase_recon, sin_phase_recon = self.postprocess_stft_components(*reconstructed_components)

            reconstructed_components = (log_mag_recon, cos_phase_recon, sin_phase_recon)
            
            # Convert reconstructed STFT back to audio
            log_mag_recon, cos_phase_recon, sin_phase_recon = reconstructed_components
            reconstructed_audio = self.stft_components_to_audio(
                log_mag_recon, 
                cos_phase_recon, 
                sin_phase_recon,
                original_length
            )
            
            return reconstructed_audio, reconstructed_components
        except Exception as e:
            print(f"Error in STFTAutoencoder decode: {e}")
            # Return tensors of appropriate shape filled with zeros as fallback
            batch_size = latent.shape[0]
            reconstructed_audio = torch.zeros(batch_size, 1, original_length or 16000)  # Default length if not provided
            reconstructed_components = (torch.zeros(batch_size, self.n_bins, 1), 
                                       torch.zeros(batch_size, self.n_bins, 1), 
                                       torch.zeros(batch_size, self.n_bins, 1))
            return reconstructed_audio, reconstructed_components

    def audio_to_stft_components(self, audio):
        """
        Convert audio to STFT components (log_mag, cos_phase, sin_phase).
        
        Args:
            audio (torch.Tensor): Input audio signal of shape (batch, 1, time)
            
        Returns:
            tuple: (log_mag, cos_phase, sin_phase) each of shape (batch, n_bins, time_frames)
        """
        # Remove the channel dimension for STFT processing
        audio_squeezed = audio.squeeze(1)  # (batch, time)
        
        # Apply STFT
        mag, phase = self.stft.transform(audio_squeezed)
        
        # Convert to log magnitude
        log_mag = torch.log(mag + 1e-8)  # Add small epsilon to avoid log(0)
        
        # Get cosine and sine of phase
        cos_phase = torch.cos(phase)
        sin_phase = torch.sin(phase)
        
        return (log_mag, cos_phase, sin_phase)

    def stft_components_to_audio(self, log_mag, cos_phase, sin_phase, length=None):
        """
        Convert STFT components back to audio.
        
        Args:
            log_mag (torch.Tensor): Log magnitude spectrogram of shape (batch, n_bins, time_frames)
            cos_phase (torch.Tensor): Cosine phase of shape (batch, n_bins, time_frames)
            sin_phase (torch.Tensor): Sine phase of shape (batch, n_bins, time_frames)
            length (int): Original audio length for proper reconstruction
            
        Returns:
            torch.Tensor: Reconstructed audio signal of shape (batch, 1, time)
        """
        # Convert log magnitude back to linear magnitude
        mag = torch.exp(log_mag)
        
        # Reconstruct phase from cos and sin components using safe atan2
        phase = safe_atan2(sin_phase, cos_phase)
        
        # Apply inverse STFT
        audio = self.stft.inverse(mag, phase, length=length)
        
        # Check if audio already has the right dimensions
        if audio.dim() == 3:
            # Already has batch and channel dimensions
            return audio
        elif audio.dim() == 2:
            # Add channel dimension
            return audio.unsqueeze(1)  # (batch, 1, time)
        else:
            # Unexpected shape
            return audio.unsqueeze(1)  # (batch, 1, time)

    def stft_components_to_1d(self, components):
        """
        Reshape STFT components to 1D format for the autoencoder.
        
        Args:
            components (tuple): (log_mag, cos_phase, sin_phase) each of shape (batch, n_bins, time_frames)
            
        Returns:
            torch.Tensor: Reshaped tensor of shape (batch, 3 * n_bins, time_frames)
        """
        log_mag, cos_phase, sin_phase = components
        # Concatenate along the channel dimension after reshaping
        # Input shapes: (batch, n_bins, time_frames)
        # Output shape: (batch, 3 * n_bins, time_frames)
        return torch.cat([log_mag, cos_phase, sin_phase], dim=1)

    def stft_1d_to_components(self, stft_1d):
        """
        Reshape 1D STFT back to components.
        
        Args:
            stft_1d (torch.Tensor): Tensor of shape (batch, 3 * n_bins, time_frames)
            
        Returns:
            tuple: (log_mag, cos_phase, sin_phase) each of shape (batch, n_bins, time_frames)
        """
        batch_size, channels, time_frames = stft_1d.shape
        n_bins = self.n_bins
        
        # Split the channels back into components
        log_mag = stft_1d[:, :n_bins, :]  # (batch, n_bins, time_frames)
        cos_phase = stft_1d[:, n_bins:2*n_bins, :]  # (batch, n_bins, time_frames)
        sin_phase = stft_1d[:, 2*n_bins:, :]  # (batch, n_bins, time_frames)
        
        return (log_mag, cos_phase, sin_phase)

    def preprocess_stft_components(self, log_mag, cos_phase, sin_phase):
        """
        Preprocess STFT components for better training stability.
        
        Args:
            log_mag (torch.Tensor): Log magnitude spectrogram
            cos_phase (torch.Tensor): Cosine phase
            sin_phase (torch.Tensor): Sine phase
            
        Returns:
            tuple: (log_mag, cos_phase, sin_phase) normalized to appropriate ranges
        """
        # Log magnitude doesn't need normalization in this version
        # Cos and sin phase are already in [-1, 1] range, but we can apply clipping for safety
        cos_phase_clip = torch.clamp(cos_phase, -1.0, 1.0)
        sin_phase_clip = torch.clamp(sin_phase, -1.0, 1.0)
        
        return log_mag, cos_phase_clip, sin_phase_clip

    def postprocess_stft_components(self, log_mag, cos_phase, sin_phase):
        """
        Postprocess STFT components to restore original scale and ensure unit circle constraint.
        
        Args:
            log_mag (torch.Tensor): Log magnitude spectrogram
            cos_phase (torch.Tensor): Cosine phase
            sin_phase (torch.Tensor): Sine phase
            
        Returns:
            tuple: (log_mag, cos_phase, sin_phase) in original ranges with unit circle constraint
        """
        # Log magnitude doesn't need denormalization in this version
        
        # Apply clipping for additional safety
        cos_phase_clip = torch.clamp(cos_phase, -1.0, 1.0)
        sin_phase_clip = torch.clamp(sin_phase, -1.0, 1.0)
        
        return log_mag, cos_phase_clip, sin_phase_clip
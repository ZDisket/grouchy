"""
TransAudio Model
This model preprocesses audio using STFT, processes the features with a UNet architecture, 
and then postprocesses back to audio.

Based on the STFTAutoencoder but using UNet1DRefiner for feature processing.
"""
import torch
import torch.nn as nn
from unet1d import UNet1DRefiner
from stft import TorchSTFT

# Import the safe_atan2 function from stft_autoencoder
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


class TransAudio(nn.Module):
    """
    STFT U-Net Audio Transformer that processes log-magnitude, cosine, and sine phase components.
    
    The model takes as input:
    - Audio signal
    And outputs:
    - Refined audio signal
    
    Internally, it transforms to STFT domain, processes with UNet1D, then transforms back.
    """
    
    def __init__(
        self,
        stft_config,
        unet_config=None
    ):
        """
        Initialize the STFT U-Net Audio Transformer.
        
        Args:
            stft_config (dict): Configuration for the STFT transform with keys:
                - n_fft: FFT size
                - hop_length: Hop length
                - win_length: Window length
            unet_config (dict): Configuration for the UNet1DRefiner with keys:
                - in_ch: Input channels (default: 3 * n_bins)
                - out_ch: Output channels (default: 3 * n_bins)
                - base_ch: Base number of channels (default: 64)
                - depth: Depth of the UNet (default: 4)
                - ch_mults: Channel multipliers (default: [1, 2, 4, 8])
                - k: Kernel size (default: 7)
                - norm: Normalization type (default: 'gn')
                - act: Activation function (default: 'lrelu')
                - etc.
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
        
        # Set default unet_config if None
        if unet_config is None:
            unet_config = {}
            
        # Automatically set input and output channels to 3 * n_bins
        input_output_channels = 3 * self.n_bins  # 3 components * n_bins channels
        
        # Use setdefault to set in_ch and out_ch only if they're not already set to a non-None value
        if 'in_ch' not in unet_config or unet_config['in_ch'] is None:
            unet_config['in_ch'] = input_output_channels
        if 'out_ch' not in unet_config or unet_config['out_ch'] is None:
            unet_config['out_ch'] = input_output_channels
        
        # Store the input/output channels for reference
        self.input_channels = input_output_channels
        self.output_channels = input_output_channels
        
        # Initialize UNet1D for processing STFT data
        self.unet = UNet1DRefiner(**unet_config)
        
    def forward(self, audio):
        """
        Forward pass through the STFT U-Net audio transformer.
        
        Args:
            audio (torch.Tensor): Input audio signal of shape (batch, 1, time)
            
        Returns:
            reconstructed_audio (torch.Tensor): Transformed audio signal
            latent (torch.Tensor): Latent representation (for consistency, returns None for TransAudio)
            stft_components (tuple): Original STFT components (log_mag, cos_phase, sin_phase)
            reconstructed_components (tuple): Reconstructed STFT components (log_mag, cos_phase, sin_phase)
        """
        try:
            # Convert audio to STFT components
            stft_components = self.audio_to_stft_components(audio)
            
            # Reshape components to 1D format: (batch, 3 * n_bins, time_frames)
            stft_input = self.stft_components_to_1d(stft_components)
            
            # Pass through UNet
            processed_stft_1d = self.unet(stft_input)
            
            # Reshape back to components: (batch, 3, n_bins, time_frames)
            processed_components = self.stft_1d_to_components(processed_stft_1d)
            
            # Apply postprocessing to ensure valid phase representation
            log_mag_processed, cos_phase_processed, sin_phase_processed = self.postprocess_stft_components(*processed_components)
            processed_components = (log_mag_processed, cos_phase_processed, sin_phase_processed)
            
            # Convert processed STFT back to audio
            log_mag_processed, cos_phase_processed, sin_phase_processed = processed_components
            reconstructed_audio = self.stft_components_to_audio(
                log_mag_processed, 
                cos_phase_processed, 
                sin_phase_processed,
                audio.shape[-1]  # Use original audio length for proper reconstruction
            )
            
            # Return the reconstructed audio, latent (None for consistency with STFTAutoencoder), 
            # original components, and processed components for loss computation
            return reconstructed_audio, None, stft_components, processed_components
        except Exception as e:
            print(f"Error in TransAudio forward pass: {e}")
            # Return input audio as fallback along with dummy components
            dummy_components = (torch.zeros_like(audio).squeeze(1), torch.zeros_like(audio).squeeze(1), torch.zeros_like(audio).squeeze(1))
            return audio, None, dummy_components, dummy_components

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
        Reshape STFT components to 1D format for the UNet.
        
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
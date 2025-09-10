import torch
import torchaudio
import os
import glob
import random
from torch.utils.data import Dataset
import numpy as np


class AudioDataset(Dataset):
    """
    Dataset class for loading and preprocessing audio files.
    
    This dataset:
    - Loads audio files from a folder
    - Resamples audio to a target sample rate if necessary
    - Cuts audio into fixed-length chunks
    - Handles caching of resampled files for faster subsequent loading
    - Skips files with less than 12k samples or that fail to load
    - Maintains a blacklist of problematic files
    - Precomputes chunk-to-file mapping for efficient random access
    """
    
    def __init__(
        self,
        audio_dir,
        sample_rate=22050,
        chunk_size=16384,
        cache_dir=None,
        file_extensions=None,
        normalize=True,
        mono=True,
        min_samples=12000
    ):
        """
        Initialize the AudioDataset.
        
        Args:
            audio_dir (str): Path to directory containing audio files
            sample_rate (int): Target sample rate for all audio
            chunk_size (int): Size of audio chunks in samples
            cache_dir (str, optional): Directory to cache resampled files. 
                                     If None, uses audio_dir + '/.cache'
            file_extensions (list, optional): List of file extensions to include.
                                            Defaults to common audio formats.
            normalize (bool): Whether to normalize audio to [-1, 1] range
            mono (bool): Whether to convert stereo to mono
            min_samples (int): Minimum number of samples required for a file to be included
        """
        self.audio_dir = audio_dir
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.normalize = normalize
        self.mono = mono
        self.min_samples = min_samples
        
        # Set default file extensions if not provided
        if file_extensions is None:
            self.file_extensions = ['.wav', '.mp3', '.flac', '.aac', '.m4a', '.ogg']
        else:
            self.file_extensions = [ext.lower() if ext.startswith('.') else f'.{ext.lower()}' 
                                  for ext in file_extensions]
        
        # Set cache directory
        if cache_dir is None:
            self.cache_dir = os.path.join(audio_dir, '.cache')
        else:
            self.cache_dir = cache_dir
            
        # Create cache directory if it doesn't exist
        if self.cache_dir and not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)
            
        # Blacklist file path
        self.blacklist_file = os.path.join(self.cache_dir, 'blacklist.txt')
        
        # Load existing blacklist
        self.blacklist = self._load_blacklist()
        
        # Find all audio files (without precomputing chunk info)
        self.audio_files = self._find_audio_files()
        
        # Cache for file chunk counts to avoid recomputing
        self._file_chunk_counts = {}
        
        # Precompute chunk-to-file mapping for efficient random access
        self._build_chunk_mapping()
        
    def _load_blacklist(self):
        """Load the blacklist of problematic files."""
        blacklist = set()
        if os.path.exists(self.blacklist_file):
            try:
                with open(self.blacklist_file, 'r') as f:
                    for line in f:
                        file_path = line.strip()
                        if file_path:
                            blacklist.add(file_path)
            except Exception as e:
                print(f"Warning: Could not load blacklist: {e}")
        return blacklist
        
    def _save_to_blacklist(self, file_path):
        """Add a file to the blacklist."""
        self.blacklist.add(file_path)
        try:
            with open(self.blacklist_file, 'a') as f:
                f.write(f"{file_path}\n")
        except Exception as e:
            print(f"Warning: Could not save to blacklist: {e}")
        
    def _find_audio_files(self):
        """Find all audio files in the directory, excluding blacklisted ones."""
        audio_files = []
        
        # Use glob to find files with specified extensions
        for ext in self.file_extensions:
            pattern = os.path.join(self.audio_dir, '**', f'*{ext}')
            audio_files.extend(glob.glob(pattern, recursive=True))
            
        # Filter out files in cache directory
        if self.cache_dir:
            cache_dir_normalized = os.path.normpath(self.cache_dir)
            audio_files = [f for f in audio_files 
                          if not os.path.normpath(f).startswith(cache_dir_normalized)]
            
        # Filter out blacklisted files
        audio_files = [f for f in audio_files if f not in self.blacklist]
            
        return sorted(audio_files)
    
    def _get_file_chunk_count(self, file_path):
        """
        Get the number of chunks in a file, with caching to avoid recomputation.
        
        Args:
            file_path (str): Path to the audio file
            
        Returns:
            int: Number of chunks in the file
        """
        if file_path in self._file_chunk_counts:
            return self._file_chunk_counts[file_path]
            
        # Check if file is blacklisted
        if file_path in self.blacklist:
            self._file_chunk_counts[file_path] = 0
            return 0
            
        try:
            # Get audio info without loading the full file
            metadata = torchaudio.info(file_path)
            audio_length = metadata.num_frames
            
            # Check if file has enough samples
            if audio_length < self.min_samples:
                print(f"Skipping {file_path}: only {audio_length} samples (< {self.min_samples})")
                self._save_to_blacklist(file_path)
                self._file_chunk_counts[file_path] = 0
                return 0
                
            # Adjust for mono conversion
            if self.mono and metadata.num_channels > 1:
                # We'll convert to mono, so length stays the same
                pass
                
            # Calculate number of chunks
            num_chunks = max(1, audio_length // self.chunk_size)
            
            # Store in cache
            self._file_chunk_counts[file_path] = num_chunks
            return num_chunks
                
        except Exception as e:
            print(f"Warning: Could not process {file_path}: {e}")
            self._save_to_blacklist(file_path)
            self._file_chunk_counts[file_path] = 0
            return 0
    
    def _build_chunk_mapping(self):
        """
        Precompute mapping from chunk indices to (file_path, chunk_start) tuples.
        This eliminates the need for traversal in __getitem__.
        """
        self._chunk_mapping = []
        cumulative_chunks = 0
        
        for file_path in self.audio_files:
            chunk_count = self._get_file_chunk_count(file_path)
            # Add mapping entries for each chunk in this file
            for chunk_idx in range(chunk_count):
                chunk_start = chunk_idx * self.chunk_size
                self._chunk_mapping.append((file_path, chunk_start))
            cumulative_chunks += chunk_count
            
        # Verify our mapping has the correct length
        assert len(self._chunk_mapping) == cumulative_chunks
    
    def _get_cached_path(self, file_path):
        """Get the path for a cached resampled file."""
        if not self.cache_dir:
            return None
            
        # Create a unique filename for the cached file
        rel_path = os.path.relpath(file_path, self.audio_dir)
        cache_filename = os.path.splitext(rel_path)[0] + f'_sr{self.sample_rate}.wav'
        cache_path = os.path.join(self.cache_dir, cache_filename)
        
        # Create directory structure if needed
        cache_dir = os.path.dirname(cache_path)
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
            
        return cache_path
    
    def _load_and_process_audio(self, file_path):
        """
        Load an audio file, resample if necessary, and return the waveform.
        
        Args:
            file_path (str): Path to the audio file
            
        Returns:
            torch.Tensor: Audio waveform of shape (channels, samples)
        """
        # Check if file is blacklisted
        if file_path in self.blacklist:
            raise ValueError(f"File {file_path} is blacklisted")
            
        try:
            # Check if we have a cached resampled version
            cache_path = self._get_cached_path(file_path)
            if cache_path and os.path.exists(cache_path):
                waveform, sr = torchaudio.load(cache_path)
                # Check if cached file has enough samples
                if waveform.shape[1] < self.min_samples:
                    raise ValueError(f"Cached file {file_path} has insufficient samples")
                return waveform
            
            # Load the original file
            waveform, sr = torchaudio.load(file_path)
            
            # Check if file has enough samples
            if waveform.shape[1] < self.min_samples:
                raise ValueError(f"File {file_path} has insufficient samples ({waveform.shape[1]} < {self.min_samples})")
            
            # Convert to mono if requested
            if self.mono and waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
                
            # Resample if necessary
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = resampler(waveform)
                
                # Save resampled version to cache
                if cache_path:
                    torchaudio.save(cache_path, waveform, self.sample_rate)
            
            # Normalize if requested
            if self.normalize:
                waveform = waveform / (waveform.abs().max() + 1e-8)
                
            return waveform
        except Exception as e:
            print(f"Error processing audio file {file_path}: {e}")
            # Add to blacklist
            self._save_to_blacklist(file_path)
            raise  # Re-raise the exception so the caller knows about the failure
    
    def __len__(self):
        """Return the total number of chunks."""
        return len(self._chunk_mapping)
    
    def __getitem__(self, idx):
        """
        Get a chunk of audio data efficiently using precomputed mapping.
        
        Args:
            idx (int): Index of the chunk to retrieve
            
        Returns:
            dict: Dictionary containing:
                - 'audio': Audio chunk tensor of shape (1, chunk_size)
                - 'file_path': Path to the source file
                - 'chunk_start': Start position of the chunk in the original file
        """
        if idx >= self.__len__():
            raise IndexError("Index out of range")
            
        # Directly get file_path and chunk_start from precomputed mapping
        file_path, chunk_start = self._chunk_mapping[idx]
                
        # Load and process the audio file
        try:
            waveform = self._load_and_process_audio(file_path)
        except Exception as e:
            # If we fail to load this file, try to get another chunk
            print(f"Error loading {file_path}: {e}")
            # Try up to 5 different chunks before giving up
            for attempt in range(5):
                new_idx = random.randint(0, self.__len__() - 1)
                if new_idx != idx:
                    try:
                        return self.__getitem__(new_idx)
                    except:
                        continue
            # If all attempts fail, return a silent chunk
            return {
                'audio': torch.zeros(1, self.chunk_size),
                'file_path': file_path,
                'chunk_start': chunk_start
            }
        
        # Extract the chunk
        chunk_end = chunk_start + self.chunk_size
        if chunk_end <= waveform.shape[1]:
            # Chunk fits completely in the waveform
            chunk = waveform[:, chunk_start:chunk_end]
        else:
            # Chunk extends beyond waveform, pad with zeros
            chunk = torch.zeros(1, self.chunk_size)
            actual_samples = waveform.shape[1] - chunk_start
            if actual_samples > 0:
                chunk[:, :actual_samples] = waveform[:, chunk_start:]
                
        # Ensure the chunk has the correct shape
        if chunk.shape[1] != self.chunk_size:
            # Pad or truncate to correct size
            if chunk.shape[1] < self.chunk_size:
                padding = self.chunk_size - chunk.shape[1]
                chunk = torch.nn.functional.pad(chunk, (0, padding))
            else:
                chunk = chunk[:, :self.chunk_size]
        
        return {
            'audio': chunk,
            'file_path': file_path,
            'chunk_start': chunk_start
        }
    
    def get_random_chunk(self):
        """
        Get a random chunk from a random file.
        
        Returns:
            dict: Dictionary containing:
                - 'audio': Audio chunk tensor of shape (1, chunk_size)
                - 'file_path': Path to the source file
        """
        if self.__len__() == 0:
            raise ValueError("Dataset is empty")
            
        idx = random.randint(0, self.__len__() - 1)
        return self[idx]
    
    def get_file_info(self, file_idx):
        """
        Get information about a specific audio file.
        
        Args:
            file_idx (int): Index of the file
            
        Returns:
            dict: File information
        """
        if file_idx >= len(self.audio_files):
            raise IndexError("File index out of range")
            
        file_path = self.audio_files[file_idx]
        # Check if file is blacklisted
        if file_path in self.blacklist:
            return {
                'file_path': file_path,
                'sample_rate': 0,
                'num_frames': 0,
                'num_channels': 0,
                'bits_per_sample': 0,
                'encoding': 'blacklisted',
                'blacklisted': True
            }
            
        try:
            metadata = torchaudio.info(file_path)
            
            return {
                'file_path': file_path,
                'sample_rate': metadata.sample_rate,
                'num_frames': metadata.num_frames,
                'num_channels': metadata.num_channels,
                'bits_per_sample': metadata.bits_per_sample,
                'encoding': metadata.encoding,
                'blacklisted': False
            }
        except Exception as e:
            print(f"Error getting info for file {file_path}: {e}")
            # Add to blacklist
            self._save_to_blacklist(file_path)
            return {
                'file_path': file_path,
                'sample_rate': 0,
                'num_frames': 0,
                'num_channels': 0,
                'bits_per_sample': 0,
                'encoding': 'error',
                'blacklisted': True
            }


def collate_fn(batch):
    """
    Collate function for DataLoader.
    
    Args:
        batch (list): List of samples from the dataset
        
    Returns:
        dict: Batched data
    """
    audios = torch.stack([item['audio'] for item in batch])
    
    return {
        'audio': audios,
        'file_paths': [item['file_path'] for item in batch],
        'chunk_starts': [item['chunk_start'] for item in batch]
    }


# Example usage:
if __name__ == "__main__":
    # Create dataset
    dataset = AudioDataset(
        audio_dir="./audio_files",
        sample_rate=22050,
        chunk_size=16384,
        cache_dir="./audio_cache",
        min_samples=12000
    )
    
    print(f"Found {len(dataset)} audio chunks from {len(dataset.audio_files)} files")
    
    # Get a random chunk
    sample = dataset.get_random_chunk()
    print(f"Sample audio shape: {sample['audio'].shape}")
    print(f"From file: {sample['file_path']}")
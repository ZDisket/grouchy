# AudioDataset

A PyTorch Dataset class for loading and preprocessing audio files for training neural networks.

## Features

- Loads audio files from a directory (recursively)
- Resamples audio to a target sample rate
- Caches resampled files for faster subsequent loading
- Cuts audio into fixed-length chunks
- Converts stereo to mono if requested
- Normalizes audio to [-1, 1] range
- Provides efficient indexing and batching

## Usage

```python
from audiodataset import AudioDataset, collate_fn
from torch.utils.data import DataLoader

# Create dataset
dataset = AudioDataset(
    audio_dir="./audio_files",
    sample_rate=22050,      # Target sample rate
    chunk_size=16384,       # Chunk size in samples
    cache_dir="./cache",    # Directory to cache resampled files
    mono=True,              # Convert to mono
    normalize=True          # Normalize to [-1, 1]
)

# Create DataLoader
dataloader = DataLoader(
    dataset, 
    batch_size=16, 
    shuffle=True, 
    collate_fn=collate_fn
)

# Iterate over batches
for batch in dataloader:
    audio = batch['audio']  # Shape: (batch_size, 1, chunk_size)
    # Use audio for training...
```

## API

### AudioDataset

```python
AudioDataset(
    audio_dir,              # Path to directory containing audio files
    sample_rate=22050,      # Target sample rate
    chunk_size=16384,       # Size of audio chunks in samples
    cache_dir=None,         # Directory to cache resampled files
    file_extensions=None,   # List of file extensions to include
    normalize=True,         # Whether to normalize audio to [-1, 1]
    mono=True               # Whether to convert stereo to mono
)
```

### Methods

- `__len__()`: Returns the total number of chunks
- `__getitem__(idx)`: Returns a chunk of audio data
- `get_random_chunk()`: Returns a random chunk from a random file
- `get_file_info(file_idx)`: Returns information about a specific audio file

### Data Format

Each item returned by the dataset is a dictionary containing:
- `'audio'`: Audio chunk tensor of shape (1, chunk_size)
- `'file_path'`: Path to the source file
- `'chunk_start'`: Start position of the chunk in the original file

## Caching

The dataset automatically caches resampled files to avoid repeated resampling. By default, cached files are stored in `{audio_dir}/.cache`, but you can specify a custom cache directory.

## Supported Formats

The dataset supports common audio formats including:
- WAV (.wav)
- MP3 (.mp3)
- FLAC (.flac)
- AAC (.aac)
- M4A (.m4a)
- OGG (.ogg)

You can customize the supported formats by passing a `file_extensions` parameter.
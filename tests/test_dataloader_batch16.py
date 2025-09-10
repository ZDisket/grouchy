"""
Test script to verify that the DataLoader works with batch size 16.
"""

import torch
from torch.utils.data import DataLoader
from audiodataset import AudioDataset, collate_fn

class ChunkDatasetWrapper(torch.utils.data.Dataset):
    """Wrapper to get chunks from AudioDataset for consistent batch sizes."""
    
    def __init__(self, audio_dataset):
        self.audio_dataset = audio_dataset
        
    def __len__(self):
        # Simplified implementation - in practice you might want to precompute this
        return max(100, len(self.audio_dataset) * 5)
        
    def __getitem__(self, idx):
        # Get a random chunk
        return self.audio_dataset.get_random_chunk()

def test_dataloader_batch_size_16():
    """Test that DataLoader works with batch size 16 using test_dataset folder."""
    
    print("Creating AudioDataset...")
    # Create dataset pointing to test_dataset folder
    dataset = AudioDataset(
        audio_dir="./test_dataset",
        sample_rate=22050,
        chunk_size=16384,
        cache_dir="./test_dataset_cache",
        min_samples=12000
    )
    
    print(f"Found {len(dataset)} audio files")
    
    # Create a wrapper dataset that provides chunks
    chunk_dataset = ChunkDatasetWrapper(dataset)
    
    # Create DataLoader with batch size 16
    dataloader = DataLoader(
        chunk_dataset,
        batch_size=16,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    print(f"Created DataLoader with batch size: {dataloader.batch_size}")
    
    # Test that we can iterate through the DataLoader and get batches of the correct size
    print("Testing DataLoader iteration...")
    try:
        for batch_idx, batch in enumerate(dataloader):
            # Check that the batch has the expected structure
            assert 'audio' in batch, "Batch missing 'audio' key"
            assert 'file_paths' in batch, "Batch missing 'file_paths' key"
            
            # Check that the audio tensor has the correct shape
            # Should be [batch_size, channels, chunk_size] = [16, 1, 16384]
            expected_shape = torch.Size([16, 1, 16384])
            actual_shape = batch['audio'].shape
            assert actual_shape == expected_shape, f"Unexpected audio tensor shape: {actual_shape}, expected: {expected_shape}"
            
            # Check that we have the right number of file paths
            assert len(batch['file_paths']) == 16, f"Unexpected number of file paths: {len(batch['file_paths'])}, expected: 16"
            
            print(f"Batch {batch_idx}: shape {actual_shape}, {len(batch['file_paths'])} files")
            
            # Test just the first few batches
            if batch_idx >= 2:
                break
                
        print("SUCCESS: DataLoader works correctly with batch size 16!")
        return True
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_dataloader_batch_size_16()
    if success:
        print("\nAll tests passed!")
    else:
        print("\nTests failed!")
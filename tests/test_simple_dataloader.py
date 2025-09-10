"""
Simple test to verify that the DataLoader works with the refactored AudioDataset.
"""

import torch
from torch.utils.data import DataLoader
from audiodataset import AudioDataset, collate_fn

def test_simple_dataloader():
    """Test that DataLoader works with the refactored AudioDataset."""
    
    print("Creating AudioDataset...")
    # Create dataset pointing to test_dataset folder
    dataset = AudioDataset(
        audio_dir="./test_dataset",
        sample_rate=22050,
        chunk_size=16384,
        cache_dir="./test_dataset_cache",
        min_samples=12000
    )
    
    print(f"Dataset reports length: {len(dataset)}")
    print(f"Number of files: {len(dataset.audio_files)}")
    
    # Test single item access
    print("\nTesting single item access...")
    try:
        item = dataset[0]
        print(f"Item audio shape: {item['audio'].shape}")
        print(f"Item file path: {item['file_path']}")
        print(f"Item chunk start: {item['chunk_start']}")
    except Exception as e:
        print(f"Error accessing single item: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Create DataLoader with batch size 16
    dataloader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    print(f"\nCreated DataLoader with batch size: {dataloader.batch_size}")
    
    # Test that we can iterate through the DataLoader
    print("Testing DataLoader iteration...")
    try:
        for batch_idx, batch in enumerate(dataloader):
            # Check that the batch has the expected structure
            assert 'audio' in batch, "Batch missing 'audio' key"
            assert 'file_paths' in batch, "Batch missing 'file_paths' key"
            assert 'chunk_starts' in batch, "Batch missing 'chunk_starts' key"
            
            # Check that the audio tensor has the correct shape
            # Should be [batch_size, channels, chunk_size] = [16, 1, 16384]
            expected_shape = torch.Size([16, 1, 16384])
            actual_shape = batch['audio'].shape
            assert actual_shape == expected_shape, f"Unexpected audio tensor shape: {actual_shape}, expected: {expected_shape}"
            
            # Check that we have the right number of file paths and chunk starts
            assert len(batch['file_paths']) == 16, f"Unexpected number of file paths: {len(batch['file_paths'])}, expected: 16"
            assert len(batch['chunk_starts']) == 16, f"Unexpected number of chunk starts: {len(batch['chunk_starts'])}, expected: 16"
            
            print(f"Batch {batch_idx}: shape {actual_shape}, {len(batch['file_paths'])} files")
            
            # Test just the first few batches
            if batch_idx >= 2:
                break
                
        print("SUCCESS: DataLoader works correctly!")
        return True
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_simple_dataloader()
    if success:
        print("\nAll tests passed!")
    else:
        print("\nTests failed!")
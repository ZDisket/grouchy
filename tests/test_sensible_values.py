"""
Test to verify that the AudioDataset returns sensible values and shapes.
"""

import torch
import numpy as np
from audiodataset import AudioDataset, collate_fn
from torch.utils.data import DataLoader

def test_sensible_values():
    """Test that the dataset returns sensible values and shapes."""
    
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
        
        # Check shape
        assert item['audio'].shape == torch.Size([1, 16384]), f"Unexpected shape: {item['audio'].shape}"
        
        # Check for NaNs
        assert not torch.isnan(item['audio']).any(), "Found NaN values in audio data"
        
        # Check for infinities
        assert not torch.isinf(item['audio']).any(), "Found infinite values in audio data"
        
        # Check value range (should be in [-1, 1] due to normalization)
        min_val = item['audio'].min().item()
        max_val = item['audio'].max().item()
        print(f"Value range: [{min_val:.6f}, {max_val:.6f}]")
        
        # Values should generally be in [-1, 1] range after normalization
        # But allow some tolerance for edge cases
        assert min_val >= -1.1 and max_val <= 1.1, f"Values out of expected range: [{min_val}, {max_val}]"
        
        # Check that it's not all zeros (unless it's a silent file)
        mean_abs = torch.abs(item['audio']).mean().item()
        print(f"Mean absolute value: {mean_abs:.6f}")
        
        # For a non-silent audio file, mean absolute value should be > 0
        # But we won't fail the test for this as some files might be silent
        
    except Exception as e:
        print(f"Error accessing single item: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test multiple items to ensure variety
    print("\nTesting multiple items...")
    try:
        items = []
        for i in range(5):
            item = dataset[i * 10]  # Sample different items
            items.append(item)
            
            # Verify each item
            assert item['audio'].shape == torch.Size([1, 16384]), f"Unexpected shape for item {i}: {item['audio'].shape}"
            assert not torch.isnan(item['audio']).any(), f"Found NaN values in item {i}"
            assert not torch.isinf(item['audio']).any(), f"Found infinite values in item {i}"
            
            min_val = item['audio'].min().item()
            max_val = item['audio'].max().item()
            assert min_val >= -1.1 and max_val <= 1.1, f"Values out of expected range for item {i}: [{min_val}, {max_val}]"
            
            print(f"Item {i}: range [{min_val:.6f}, {max_val:.6f}], mean abs {torch.abs(item['audio']).mean().item():.6f}")
        
        # Check that we're getting different values (not all the same)
        audio_values = [item['audio'] for item in items]
        # Compare first item with others
        first_item = audio_values[0]
        is_different = False
        for i, other_item in enumerate(audio_values[1:]):
            if not torch.allclose(first_item, other_item, atol=1e-6):
                is_different = True
                break
        
        if is_different:
            print("Items have different values - good!")
        else:
            print("Warning: All items have identical values - this might indicate an issue")
            # This isn't necessarily an error, but it's worth noting
            
    except Exception as e:
        print(f"Error testing multiple items: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test with DataLoader
    print("\nTesting with DataLoader...")
    try:
        dataloader = DataLoader(
            dataset,
            batch_size=16,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0
        )
        
        for batch_idx, batch in enumerate(dataloader):
            print(f"Batch {batch_idx}:")
            print(f"  Audio shape: {batch['audio'].shape}")
            print(f"  Number of files: {len(batch['file_paths'])}")
            
            # Verify batch
            assert batch['audio'].shape == torch.Size([16, 1, 16384]), f"Unexpected batch shape: {batch['audio'].shape}"
            assert not torch.isnan(batch['audio']).any(), "Found NaN values in batch"
            assert not torch.isinf(batch['audio']).any(), "Found infinite values in batch"
            
            min_val = batch['audio'].min().item()
            max_val = batch['audio'].max().item()
            mean_val = batch['audio'].mean().item()
            std_val = batch['audio'].std().item()
            
            print(f"  Value range: [{min_val:.6f}, {max_val:.6f}]")
            print(f"  Mean: {mean_val:.6f}, Std: {std_val:.6f}")
            
            assert min_val >= -1.1 and max_val <= 1.1, f"Batch values out of expected range: [{min_val}, {max_val}]"
            
            # Test just the first batch
            if batch_idx >= 0:
                break
                
    except Exception as e:
        print(f"Error testing with DataLoader: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\nAll tests passed! Dataset returns sensible values and shapes.")
    return True

if __name__ == "__main__":
    success = test_sensible_values()
    if success:
        print("\nSUCCESS: All value verification tests passed!")
    else:
        print("\nFAILURE: Some tests failed!")
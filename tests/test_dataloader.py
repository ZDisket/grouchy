import torch
from torch.utils.data import DataLoader
from audiodataset import AudioDataset, collate_fn

class ChunkDatasetWrapper(torch.utils.data.Dataset):
    """Wrapper to get chunks from AudioDataset for consistent batch sizes."""
    
    def __init__(self, audio_dataset):
        self.audio_dataset = audio_dataset
        
    def __len__(self):
        # This is a simplification - in practice, you might want to implement
        # a more sophisticated way to determine the number of chunks
        return len(self.audio_dataset) * 10  # Approximate number of chunks per file
        
    def __getitem__(self, idx):
        # Get a random chunk
        return self.audio_dataset.get_random_chunk()

def test_dataloader_batch_size_16():
    """Test that DataLoader works with batch size 16 using test_dataset folder."""
    
    # Create dataset pointing to test_dataset folder
    dataset = AudioDataset(
        audio_dir="./test_dataset",
        sample_rate=22050,
        chunk_size=16384,
        cache_dir="./test_dataset_cache",
        min_samples=12000
    )
    
    print(f"Found {len(dataset)} audio files")
    
    # Test file-based access
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"File sample audio shape: {sample['audio'].shape}")
        print(f"From file: {sample['file_path']}")
    
    # Test random chunk access
    try:
        chunk = dataset.get_random_chunk()
        print(f"Random chunk shape: {chunk['audio'].shape}")
        print(f"From file: {chunk['file_path']}")
    except Exception as e:
        print(f"Could not get random chunk: {e}")
    
    # Test sequential chunk access
    print("\nTesting sequential chunk access:")
    try:
        for i in range(5):  # Get 5 sequential chunks
            chunk = dataset.get_sequential_chunk()
            print(f"Sequential chunk {i}:")
            print(f"  Audio shape: {chunk['audio'].shape}")
            print(f"  From file: {chunk['file_path']}")
            print(f"  Chunk start: {chunk['chunk_start']}")
    except Exception as e:
        print(f"Error during sequential chunk access: {e}")
        import traceback
        traceback.print_exc()
    
    # Create DataLoader with batch size 16 using chunks
    chunk_dataset = ChunkDatasetWrapper(dataset)
    dataloader = DataLoader(
        chunk_dataset,
        batch_size=16,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0  # Set to 0 for easier debugging
    )
    
    print(f"\nCreated DataLoader with batch size: {dataloader.batch_size}")
    
    # Test iterating through DataLoader with chunks
    try:
        batch_count = 0
        for batch_idx, batch in enumerate(dataloader):
            batch_count += 1
            print(f"Chunk Batch {batch_idx}:")
            print(f"  Audio tensor shape: {batch['audio'].shape}")
            print(f"  Number of chunks in batch: {len(batch['file_paths'])}")
            
            # All chunks should have the same size
            assert batch['audio'].shape == torch.Size([16, 1, 16384]), f"Unexpected shape: {batch['audio'].shape}"
            
            if batch_idx >= 2:  # Only test first few batches to avoid too much output
                break
                
        print(f"Successfully processed {batch_count} chunk batches with DataLoader")
        
    except Exception as e:
        print(f"Error during DataLoader iteration with chunks: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_dataloader_batch_size_16()
#!/usr/bin/env python3
"""
Simple test script to verify tqdm imports work correctly
"""

try:
    from tqdm import tqdm
    print("PASS: tqdm import successful")
    
    # Test basic functionality
    import time
    for i in tqdm(range(5), desc="Testing tqdm"):
        time.sleep(0.1)
    
    print("PASS: tqdm functionality verified")
    
except ImportError as e:
    print(f"FAIL: Failed to import tqdm: {e}")
except Exception as e:
    print(f"FAIL: Error testing tqdm: {e}")
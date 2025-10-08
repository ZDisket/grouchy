import torch
import torch.nn.functional as F
import torch.nn as nn
from discriminators import MultiPeriodDiscriminator, MultiScaleDiscriminator, DiscriminatorP, DiscriminatorS

def test_discriminator_forward_pass_with_se():
    """
    Test to ensure the forward pass of discriminators is successful with SE blocks enabled
    """
    print("Testing Discriminator forward passes with SE blocks enabled...")
    
    # Test individual discriminators
    print("Testing DiscriminatorP with SE blocks enabled...")
    disc_p = DiscriminatorP(period=5, use_se_blocks=True)
    test_input_p = torch.randn(2, 1, 16000)  # Batch size 2, 1 channel, 16000 samples
    try:
        output_p, fmap_p = disc_p(test_input_p)
        print(f"DiscriminatorP output shape: {output_p.shape}")
        print(f"Number of feature maps: {len(fmap_p)}")
        print("[SUCCESS] DiscriminatorP forward pass successful with SE blocks enabled")
    except Exception as e:
        print(f"[ERROR] DiscriminatorP forward pass failed: {e}")
        return False

    print("\nTesting DiscriminatorS with SE blocks enabled...")
    disc_s = DiscriminatorS(use_se_blocks=True)
    test_input_s = torch.randn(2, 1, 16000)  # Batch size 2, 1 channel, 16000 samples
    try:
        output_s, fmap_s = disc_s(test_input_s)
        print(f"DiscriminatorS output shape: {output_s.shape}")
        print(f"Number of feature maps: {len(fmap_s)}")
        print("[SUCCESS] DiscriminatorS forward pass successful with SE blocks enabled")
    except Exception as e:
        print(f"[ERROR] DiscriminatorS forward pass failed: {e}")
        return False

    # Test multi-discriminators
    print("\nTesting MultiPeriodDiscriminator with SE blocks enabled...")
    mpd = MultiPeriodDiscriminator(use_se_blocks=True)
    y_real = torch.randn(2, 1, 16000)
    y_generated = torch.randn(2, 1, 16000)
    try:
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = mpd(y_real, y_generated)
        print(f"MultiPeriodDiscriminator real outputs: {len(y_d_rs)}")
        print(f"MultiPeriodDiscriminator generated outputs: {len(y_d_gs)}")
        print(f"MultiPeriodDiscriminator real feature maps: {len(fmap_rs)}")
        print(f"MultiPeriodDiscriminator generated feature maps: {len(fmap_gs)}")
        print("[SUCCESS] MultiPeriodDiscriminator forward pass successful with SE blocks enabled")
    except Exception as e:
        print(f"[ERROR] MultiPeriodDiscriminator forward pass failed: {e}")
        return False

    print("\nTesting MultiScaleDiscriminator with SE blocks enabled...")
    msd = MultiScaleDiscriminator(use_se_blocks=True)
    try:
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = msd(y_real, y_generated)
        print(f"MultiScaleDiscriminator real outputs: {len(y_d_rs)}")
        print(f"MultiScaleDiscriminator generated outputs: {len(y_d_gs)}")
        print(f"MultiScaleDiscriminator real feature maps: {len(fmap_rs)}")
        print(f"MultiScaleDiscriminator generated feature maps: {len(fmap_gs)}")
        print("[SUCCESS] MultiScaleDiscriminator forward pass successful with SE blocks enabled")
    except Exception as e:
        print(f"[ERROR] MultiScaleDiscriminator forward pass failed: {e}")
        return False

    print("\n[SUCCESS] All discriminator forward passes successful with SE blocks enabled!")
    return True


def test_discriminator_forward_pass_without_se():
    """
    Test to ensure the forward pass of discriminators still works without SE blocks enabled
    """
    print("\nTesting Discriminator forward passes without SE blocks enabled...")
    
    # Test individual discriminators
    print("Testing DiscriminatorP without SE blocks enabled...")
    disc_p = DiscriminatorP(period=5, use_se_blocks=False)
    test_input_p = torch.randn(2, 1, 16000)  # Batch size 2, 1 channel, 16000 samples
    try:
        output_p, fmap_p = disc_p(test_input_p)
        print(f"DiscriminatorP output shape: {output_p.shape}")
        print(f"Number of feature maps: {len(fmap_p)}")
        print("[SUCCESS] DiscriminatorP forward pass successful without SE blocks enabled")
    except Exception as e:
        print(f"[ERROR] DiscriminatorP forward pass failed: {e}")
        return False

    print("\nTesting DiscriminatorS without SE blocks enabled...")
    disc_s = DiscriminatorS(use_se_blocks=False)
    test_input_s = torch.randn(2, 1, 16000)  # Batch size 2, 1 channel, 16000 samples
    try:
        output_s, fmap_s = disc_s(test_input_s)
        print(f"DiscriminatorS output shape: {output_s.shape}")
        print(f"Number of feature maps: {len(fmap_s)}")
        print("[SUCCESS] DiscriminatorS forward pass successful without SE blocks enabled")
    except Exception as e:
        print(f"[ERROR] DiscriminatorS forward pass failed: {e}")
        return False

    # Test multi-discriminators
    print("\nTesting MultiPeriodDiscriminator without SE blocks enabled...")
    mpd = MultiPeriodDiscriminator(use_se_blocks=False)
    y_real = torch.randn(2, 1, 16000)
    y_generated = torch.randn(2, 1, 16000)
    try:
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = mpd(y_real, y_generated)
        print(f"MultiPeriodDiscriminator real outputs: {len(y_d_rs)}")
        print(f"MultiPeriodDiscriminator generated outputs: {len(y_d_gs)}")
        print(f"MultiPeriodDiscriminator real feature maps: {len(fmap_rs)}")
        print(f"MultiPeriodDiscriminator generated feature maps: {len(fmap_gs)}")
        print("[SUCCESS] MultiPeriodDiscriminator forward pass successful without SE blocks enabled")
    except Exception as e:
        print(f"[ERROR] MultiPeriodDiscriminator forward pass failed: {e}")
        return False

    print("\nTesting MultiScaleDiscriminator without SE blocks enabled...")
    msd = MultiScaleDiscriminator(use_se_blocks=False)
    try:
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = msd(y_real, y_generated)
        print(f"MultiScaleDiscriminator real outputs: {len(y_d_rs)}")
        print(f"MultiScaleDiscriminator generated outputs: {len(y_d_gs)}")
        print(f"MultiScaleDiscriminator real feature maps: {len(fmap_rs)}")
        print(f"MultiScaleDiscriminator generated feature maps: {len(fmap_gs)}")
        print("[SUCCESS] MultiScaleDiscriminator forward pass successful without SE blocks enabled")
    except Exception as e:
        print(f"[ERROR] MultiScaleDiscriminator forward pass failed: {e}")
        return False

    print("\n[SUCCESS] All discriminator forward passes successful without SE blocks enabled!")
    return True


if __name__ == "__main__":
    success_with_se = test_discriminator_forward_pass_with_se()
    success_without_se = test_discriminator_forward_pass_without_se()
    
    if success_with_se and success_without_se:
        print("\n[ALL TESTS PASSED] All tests passed!")
    else:
        print("\n[SOME TESTS FAILED] Some tests failed!")
        exit(1)
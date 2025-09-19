# Discriminator Tests

This directory contains tests for the discriminator components used in GAN-based training.

## Test Coverage

The tests in `test_discriminators.py` validate:

1. **Imports**: All discriminator components can be imported successfully
2. **SE Blocks**: Squeeze-and-Excitation blocks function correctly in both 1D and 2D
3. **Individual Period Discriminator**: The base `DiscriminatorP` class works correctly
4. **Multi-Period Discriminator (MPD)**: The MPD works with and without SE blocks
5. **Multi-Scale Discriminator (MSD)**: The MSD works with and without SE blocks
6. **Loss Functions**: All loss functions (`discriminator_loss`, `generator_loss`, `feature_loss`) work correctly
7. **Full Forward Pass**: Both discriminators can process real and generated audio samples
8. **Configuration Options**: Discriminators work with different configuration options (SE blocks enabled/disabled)

## Running the Tests

To run the discriminator tests:

```bash
cd tests
python test_discriminators.py
```

## Test Results

All tests should pass without errors. The tests create synthetic audio data and verify that:
- All components can be instantiated
- Forward passes produce expected output shapes
- Loss functions compute scalar values correctly
- SE blocks can be enabled/disabled properly
# Using Discriminators in iSTFTNet Training

This document explains how to use the discriminators in the iSTFTNet training pipeline.

## Overview

The iSTFTNet model uses two types of discriminators for adversarial training:
1. **Multi-Period Discriminator (MPD)** - Evaluates audio signals in the time domain at different periods
2. **Multi-Scale Discriminator (MSD)** - Evaluates audio signals at different scales (resolutions)

Both discriminators work together to provide rich feedback to the generator during training.

## Discriminator Components

### Multi-Period Discriminator (MPD)
- Uses 5 `DiscriminatorP` instances with periods [5, 7, 11, 17, 23]
- Each `DiscriminatorP` analyzes the signal with a specific periodicity
- Particularly effective at capturing temporal patterns in audio

### Multi-Scale Discriminator (MSD)
- Uses 3 `DiscriminatorS` instances
- Each operates at a different resolution (scale) of the audio signal
- Effective at capturing both fine-grained and coarse features

## Integration in Training

### Initialization
```python
# Initialize discriminators
use_se_blocks = getattr(h, 'use_se_blocks', False)
mpd = MultiPeriodDiscriminator(use_se_blocks=use_se_blocks).to(device)
msd = MultiScaleDiscriminator(use_se_blocks=use_se_blocks).to(device)
```

### Discriminator Training Loop
During training, discriminators are updated with real and generated samples:

```python
# Zero gradients
optim_d.zero_grad()

# MPD - Multi-Period Discriminator
y_df_hat_r, y_df_hat_g, _, _ = mpd(y, y_g_hat.detach())
loss_disc_f, losses_disc_f_r, losses_disc_f_g = discriminator_loss(y_df_hat_r, y_df_hat_g)

# MSD - Multi-Scale Discriminator
y_ds_hat_r, y_ds_hat_g, _, _ = msd(y, y_g_hat.detach())
loss_disc_s, losses_disc_s_r, losses_disc_s_g = discriminator_loss(y_ds_hat_r, y_ds_hat_g)

# Total discriminator loss
loss_disc_all = loss_disc_s + loss_disc_f

# Backpropagate and update
scaler.scale(loss_disc_all).backward()
scaler.step(optim_d)
```

### Generator Training with Adversarial Loss
The generator is trained to fool the discriminators:

```python
# Generator forward pass
y_g_hat = generator(x)

# Get discriminator outputs for generated samples (without detaching)
y_df_hat_r, y_df_hat_g, fmap_f_r, fmap_f_g = mpd(y, y_g_hat)
y_ds_hat_r, y_ds_hat_g, fmap_s_r, fmap_s_g = msd(y, y_g_hat)

# Compute feature matching losses
loss_fm_f = feature_loss(fmap_f_r, fmap_f_g)
loss_fm_s = feature_loss(fmap_s_r, fmap_s_g)

# Compute generator adversarial losses
loss_gen_f, losses_gen_f = generator_loss(y_df_hat_g)
loss_gen_s, losses_gen_s = generator_loss(y_ds_hat_g)

# Total generator loss (combines adversarial and feature matching)
loss_gen_all = loss_gen_s + loss_gen_f + (loss_fm_s + loss_fm_f) + other_losses
```

## Special Features

### SE Blocks Support
Both discriminators support Squeeze-and-Excitation blocks that can be enabled with:
```python
use_se_blocks = True
mpd = MultiPeriodDiscriminator(use_se_blocks=use_se_blocks)
msd = MultiScaleDiscriminator(use_se_blocks=use_se_blocks)
```

### Pretraining Mode
During generator pretraining, discriminator updates are disabled:
```python
# Check if we're in pretraining mode
if not pretraining_active:
    # Update discriminators
    optim_d.zero_grad()
    # ... discriminator computations ...
    scaler.step(optim_d)
else:
    # Skip discriminator updates
    loss_disc_all = torch.tensor(0.0, device=device)
```

## Loss Functions

### Discriminator Loss
```python
def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    r_losses = []
    g_losses = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1-dr)**2)  # Real samples should be classified as 1
        g_loss = torch.mean(dg**2)      # Generated samples should be classified as 0
        loss += (r_loss + g_loss)
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())
    return loss, r_losses, g_losses
```

### Generator Loss
```python
def generator_loss(disc_outputs):
    loss = 0
    gen_losses = []
    for dg in disc_outputs:
        l = torch.mean((1-dg)**2)  # Generated samples should be classified as 1 (fooling the discriminator)
        gen_losses.append(l)
        loss += l
    return loss, gen_losses
```

### Feature Matching Loss
```python
def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            rl, gl = auto_slice_2nd_dim(rl, gl)
            loss += torch.mean(torch.abs(rl - gl))
    return loss*2
```

## Configuration

Discriminator-specific configuration options in the config JSON:

```json
{
  "use_se_blocks": false,
  "feature_matching_loss_weight": 1.0,
  "gen_s_loss_weight": 1.0,
  "gen_f_loss_weight": 1.0
}
```

## Best Practices

1. **Balanced Training**: Ensure both generator and discriminator are trained in balance. Overpowering either can lead to training instability.

2. **Gradient Clipping**: Use gradient clipping to prevent exploding gradients:
   ```python
   d_grad_norm = torch.nn.utils.clip_grad_norm_(itertools.chain(msd.parameters(), mpd.parameters()), max_norm=5.0)
   ```

3. **Loss Weighting**: Adjust the weights of different loss components based on your specific dataset and requirements.

4. **Validation**: Monitor discriminator losses during validation to ensure neither the generator nor discriminator is overpowering the other.

5. **Pretraining**: Consider using generator pretraining for a certain number of steps before enabling adversarial training to ensure stable convergence.
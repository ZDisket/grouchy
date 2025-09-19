import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.nn import Conv1d, Conv2d, AvgPool1d
from torch.nn.utils import weight_norm, spectral_norm
from utils import get_padding

LRELU_SLOPE = 0.1


class SEBlock1D(nn.Module):
    """
    Lightweight Squeeze-Excite attention.
    """

    def __init__(self, in_channels, reduction=16):
        super(SEBlock1D, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)


class SEBlock2D(nn.Module):
    """
    Squeeze-Excite attention for 2D convolutions.
    """

    def __init__(self, in_channels, reduction=16):
        super(SEBlock2D, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class DiscriminatorP(torch.nn.Module):
    def __init__(self, period, kernel_size=5, stride=3, use_spectral_norm=False, use_se_blocks=False):
        super(DiscriminatorP, self).__init__()
        self.period = period
        self.use_se_blocks = use_se_blocks
        norm_f = weight_norm if use_spectral_norm == False else spectral_norm
        
        # Create conv layers
        conv_layers = [
            norm_f(Conv2d(1, 32, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            norm_f(Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            norm_f(Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            norm_f(Conv2d(512, 1024, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            norm_f(Conv2d(1024, 1024, (kernel_size, 1), 1, padding=(2, 0))),
        ]
        self.convs = nn.ModuleList(conv_layers)
        
        # Create SE blocks if enabled (after layers 2 and 4)
        if self.use_se_blocks:
            self.se_blocks = nn.ModuleList([
                SEBlock2D(128),  # After conv layer 2
                SEBlock2D(1024)  # After conv layer 4
            ])
        else:
            self.se_blocks = nn.ModuleList()
        
        self.conv_post = norm_f(Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):
        fmap = []

        # 1d to 2d
        b, c, t = x.shape
        if t % self.period != 0: # pad first
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)

        # Apply convolutions with optional SE blocks
        se_idx = 0
        for i, l in enumerate(self.convs):
            x = l(x)
            x = F.leaky_relu(x, LRELU_SLOPE)
            
            # Apply SE block after layers 2 and 4 (indices 1 and 3)
            if self.use_se_blocks and i in [1, 3] and se_idx < len(self.se_blocks):
                x = self.se_blocks[se_idx](x)
                se_idx += 1
                
            fmap.append(x)
            
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)

        return x, fmap


class MultiPeriodDiscriminator(torch.nn.Module):
    def __init__(self, use_se_blocks=False):
        super(MultiPeriodDiscriminator, self).__init__()
        self.discriminators = nn.ModuleList([
            DiscriminatorP(5, use_se_blocks=use_se_blocks),
            DiscriminatorP(7, use_se_blocks=use_se_blocks),
            DiscriminatorP(11, use_se_blocks=use_se_blocks),
            DiscriminatorP(17, use_se_blocks=use_se_blocks),
            DiscriminatorP(23, use_se_blocks=use_se_blocks),
        ])

    def forward(self, y, y_hat):
        y_d_rs = []
        y_d_gs = []
        fmap_rs = []
        fmap_gs = []

        for i, d in enumerate(self.discriminators):
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            fmap_rs.append(fmap_r)
            y_d_gs.append(y_d_g)
            fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class DiscriminatorS(torch.nn.Module):
    def __init__(self, use_spectral_norm=False, use_se_blocks=False):
        super(DiscriminatorS, self).__init__()
        self.use_se_blocks = use_se_blocks
        norm_f = weight_norm if use_spectral_norm == False else spectral_norm
        
        # Create conv layers
        conv_layers = [
            norm_f(Conv1d(1, 128, 15, 1, padding=7)),
            norm_f(Conv1d(128, 128, 41, 2, groups=4, padding=20)),
            norm_f(Conv1d(128, 256, 41, 2, groups=16, padding=20)),
            norm_f(Conv1d(256, 512, 41, 4, groups=16, padding=20)),
            norm_f(Conv1d(512, 1024, 41, 4, groups=16, padding=20)),
            norm_f(Conv1d(1024, 1024, 41, 1, groups=16, padding=20)),
            norm_f(Conv1d(1024, 1024, 5, 1, padding=2)),
        ]
        self.convs = nn.ModuleList(conv_layers)
        
        # Create SE blocks if enabled (after layers 2, 4, and 6)
        if self.use_se_blocks:
            self.se_blocks = nn.ModuleList([
                SEBlock1D(128),   # After conv layer 2
                SEBlock1D(512),   # After conv layer 4
                SEBlock1D(1024)   # After conv layer 6
            ])
        else:
            self.se_blocks = nn.ModuleList()
        
        self.conv_post = norm_f(Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x):
        fmap = []
        
        # Apply convolutions with optional SE blocks
        se_idx = 0
        for i, l in enumerate(self.convs):
            x = l(x)
            x = F.leaky_relu(x, LRELU_SLOPE)
            
            # Apply SE block after layers 2, 4, and 6 (indices 1, 3, and 5)
            if self.use_se_blocks and i in [1, 3, 5] and se_idx < len(self.se_blocks):
                x = self.se_blocks[se_idx](x)
                se_idx += 1
                
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)

        return x, fmap


class MultiScaleDiscriminator(torch.nn.Module):
    def __init__(self, use_se_blocks=False):
        super(MultiScaleDiscriminator, self).__init__()
        self.discriminators = nn.ModuleList([
            DiscriminatorS(use_spectral_norm=True, use_se_blocks=use_se_blocks),
            DiscriminatorS(use_se_blocks=use_se_blocks),
            DiscriminatorS(use_se_blocks=use_se_blocks),
        ])
        self.meanpools = nn.ModuleList([
            AvgPool1d(4, 2, padding=2),
            AvgPool1d(4, 2, padding=2)
        ])

    def forward(self, y, y_hat):
        y_d_rs = []
        y_d_gs = []
        fmap_rs = []
        fmap_gs = []
        for i, d in enumerate(self.discriminators):
            if i != 0:
                y = self.meanpools[i-1](y)
                y_hat = self.meanpools[i-1](y_hat)
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            fmap_rs.append(fmap_r)
            y_d_gs.append(y_d_g)
            fmap_gs.append(fmap_g)

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


def auto_slice_2nd_dim(tens1, tens2):
    if tens1.size(2) > tens2.size(2):
        tens1 = tens1[:,:,:tens2.size(2)]
    if tens2.size(2) > tens1.size(2):
        tens2 = tens2[:,:,:tens1.size(2)]

    return tens1, tens2
    

def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            rl, gl = auto_slice_2nd_dim(rl, gl)
            loss += torch.mean(torch.abs(rl - gl))

    return loss*2


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    r_losses = []
    g_losses = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1-dr)**2)
        g_loss = torch.mean(dg**2)
        loss += (r_loss + g_loss)
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())

    return loss, r_losses, g_losses


def generator_loss(disc_outputs):
    loss = 0
    gen_losses = []
    for dg in disc_outputs:
        l = torch.mean((1-dg)**2)
        gen_losses.append(l)
        loss += l

    return loss, gen_losses
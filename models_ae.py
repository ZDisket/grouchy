import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm as apply_weight_norm


# Scripting this brings model speed up 1.4x
@torch.jit.script
def snake(x, alpha):
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    x = x.reshape(shape)
    return x

class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return snake(x, self.alpha)

def _get_activation(name_or_module, channels=None):
    if callable(name_or_module):
        return name_or_module
    name = (name_or_module or "relu").lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "leaky_relu":
        return nn.LeakyReLU(0.2, inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name == "silu" or name == "swish":
        return nn.SiLU(inplace=True)
    if name == "mish":
        return nn.Mish()
    if name == "tanh":
        return nn.Tanh()
    if name == "prelu":
        return nn.PReLU()
    if name == "elu":
        return nn.ELU(inplace=True)
    if name == "selu":
        return nn.SELU(inplace=True)
    if name == "snake":
        if channels is None:
            raise ValueError("Channels must be specified for Snake activation")
        return Snake1d(channels)
    if name == "identity" or name == "none":
        return nn.Identity()
    raise ValueError("Unknown activation: %s" % name_or_module)


def _same_padding_1d(kernel_size, dilation):
    # Keeps length when stride=1
    return (dilation * (kernel_size - 1)) // 2


def _norm_1d(kind, num_channels, num_groups):
    if kind is None or kind == "none":
        return nn.Identity()
    kind = kind.lower()
    if kind == "group":
        # GroupNorm over channels (N, C, T). num_groups must divide num_channels.
        g = min(num_groups, num_channels)
        while num_channels % g != 0 and g > 1:
            g -= 1
        return nn.GroupNorm(g, num_channels)
    if kind == "layer":
        # LayerNorm over channels for each timestep = GroupNorm with 1 group
        return nn.GroupNorm(1, num_channels)
    if kind == "weight":
        # Weight norm is applied directly to conv layers; no separate norm module.
        return nn.Identity()
    raise ValueError("Unknown norm kind: %s" % kind)


class ResidualBlock1D(nn.Module):
    """
    Residual block (1D) with:
      - Configurable activation
      - All standard Conv1d params (kernel_size, stride, padding, dilation, groups, bias)
      - Configurable normalization: 'weight', 'layer', 'group', or 'none'
      - If stride < 0, uses ConvTranspose1d (upsampling block). 'stride' magnitude is the upsample factor.
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,                   # if negative -> transposed conv with abs(stride)
        padding=None,               # if None, set to "same" for stride=1
        dilation=1,
        groups=1,
        bias=True,
        padding_mode="zeros",       # only used for Conv1d
        activation="snake",
        norm="none",                # 'none' | 'weight' | 'layer' | 'group'
        num_groups=8,
        post_add_activation=True,   # apply activation after residual addition
        output_padding=None         # only for transposed conv; None -> 0
    ):
        super().__init__()

        if padding is None:
            padding = _same_padding_1d(kernel_size, dilation)

        self.is_transposed = stride < 0
        self.stride = abs(int(stride))
        if self.stride == 0:
            raise ValueError("stride cannot be 0")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.post_add_activation = post_add_activation
        self.norm_kind = (norm or "none").lower()

        act = _get_activation(activation, out_channels)
        self.act1 = act
        self.act2 = _get_activation(activation, out_channels) if post_add_activation else nn.Identity()

        # Main path: first conv may down/up-sample using stride or transposed stride
        if self.is_transposed:
            # ConvTranspose1d doesn't support padding_mode; use padding only
            self.conv1 = nn.ConvTranspose1d(
                in_channels, out_channels,
                kernel_size=kernel_size, stride=self.stride,
                padding=padding, output_padding=(0 if output_padding is None else output_padding),
                dilation=dilation, groups=groups, bias=bias
            )
        else:
            self.conv1 = nn.Conv1d(
                in_channels, out_channels,
                kernel_size=kernel_size, stride=self.stride,
                padding=padding, dilation=dilation, groups=groups,
                bias=bias, padding_mode=padding_mode
            )

        # Second conv is always stride=1 and same type as the down/up direction
        if self.is_transposed:
            self.conv2 = nn.ConvTranspose1d(
                out_channels, out_channels,
                kernel_size=kernel_size, stride=1,
                padding=padding, output_padding=0,
                dilation=dilation, groups=groups, bias=bias
            )
        else:
            self.conv2 = nn.Conv1d(
                out_channels, out_channels,
                kernel_size=kernel_size, stride=1,
                padding=padding, dilation=dilation, groups=groups,
                bias=bias, padding_mode=padding_mode
            )

        # Normalizations
        self.norm1 = _norm_1d(self.norm_kind, out_channels, num_groups)
        self.norm2 = _norm_1d(self.norm_kind, out_channels, num_groups)

        # Weight norm wrapping (replaces separate norm)
        if self.norm_kind == "weight":
            self.conv1 = apply_weight_norm(self.conv1)
            self.conv2 = apply_weight_norm(self.conv2)

        # Skip path: match channels and time sampling as needed
        needs_skip = (in_channels != out_channels) or (self.stride != 1)
        if needs_skip:
            if self.is_transposed:
                self.skip = nn.ConvTranspose1d(
                    in_channels, out_channels,
                    kernel_size=1, stride=self.stride,
                    padding=0, output_padding=(0 if output_padding is None else output_padding),
                    bias=True
                )
            else:
                self.skip = nn.Conv1d(
                    in_channels, out_channels,
                    kernel_size=1, stride=self.stride,
                    padding=0, bias=True
                )
            if self.norm_kind == "weight":
                self.skip = apply_weight_norm(self.skip)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        identity = self.skip(x)

        y = self.conv1(x)
        y = self.norm1(y)
        y = self.act1(y)

        y = self.conv2(y)
        y = self.norm2(y)

        y = y + identity
        y = self.act2(y)
        return y


class Autoencoder1D(nn.Module):
    """
    Stacks ResidualBlock1D layers into an encoder/decoder.
    - channels: list of channel sizes for each stage. Length N+1.
      Block i maps channels[i] -> channels[i+1].
    - strides, kernel_sizes, dilations: lists of length N (encoder).
    - Decoder uses the SAME lists but reversed. Strides are negated on the
      decoder side so that downsampling in the encoder becomes upsampling in the decoder.
      (If a stride is 1, it remains 1.)
    - Optionally provide decoder_output_paddings (list of length N, used reversed)
      to fine-tune output lengths of ConvTranspose1d in the decoder blocks.
    """
    def __init__(
        self,
        in_channels,
        channels,                 # e.g. [C_in, 64, 128, 256]
        strides,                  # len N
        kernel_sizes,             # len N
        dilations,                # len N
        activation="snake",
        norm="none",
        num_groups=8,
        bias=True,
        padding_mode="zeros",
        post_add_activation=True,
        decoder_output_paddings=None
    ):
        super().__init__()

        assert len(channels) >= 2, "channels must have length >= 2 (includes input and last)"
        n = len(channels) - 1
        for lst, name in [(strides, "strides"), (kernel_sizes, "kernel_sizes"), (dilations, "dilations")]:
            assert len(lst) == n, "Length of %s must be len(channels)-1" % name

        if decoder_output_paddings is not None:
            assert len(decoder_output_paddings) == n, "decoder_output_paddings must match number of stages"

        # ------- Encoder -------
        enc_blocks = []
        for i in range(n):
            c_in = channels[i]
            c_out = channels[i+1]
            s = strides[i]
            k = kernel_sizes[i]
            d = dilations[i]

            enc_blocks.append(
                ResidualBlock1D(
                    in_channels=c_in,
                    out_channels=c_out,
                    kernel_size=k,
                    stride=s,
                    dilation=d,
                    padding=None,             # "same" when stride=1 via helper in block
                    groups=1,
                    bias=bias,
                    padding_mode=padding_mode,
                    activation=activation,
                    norm=norm,
                    num_groups=num_groups,
                    post_add_activation=post_add_activation
                )
            )
        self.encoder = nn.ModuleList(enc_blocks)

        # ------- Decoder (reverse lists) -------
        dec_blocks = []
        rev_channels = list(channels[::-1])         # maps back to channels[0]
        rev_strides = list(strides[::-1])
        rev_kernels = list(kernel_sizes[::-1])
        rev_dils = list(dilations[::-1])
        rev_outpads = list(decoder_output_paddings[::-1]) if decoder_output_paddings is not None else [None]*n

        for i in range(n):
            c_in = rev_channels[i]
            c_out = rev_channels[i+1]

            s_enc = rev_strides[i]
            # Mirror the operation: downsample s>1 -> upsample with -s; s==1 stays 1
            s_dec = -abs(s_enc) if abs(s_enc) != 1 else 1

            k = rev_kernels[i]
            d = rev_dils[i]
            outpad = rev_outpads[i]

            dec_blocks.append(
                ResidualBlock1D(
                    in_channels=c_in,
                    out_channels=c_out,
                    kernel_size=k,
                    stride=s_dec,
                    dilation=d,
                    padding=None,
                    groups=1,
                    bias=bias,
                    padding_mode=padding_mode,
                    activation=activation,
                    norm=norm,
                    num_groups=num_groups,
                    post_add_activation=post_add_activation,
                    output_padding=outpad
                )
            )
        self.decoder = nn.ModuleList(dec_blocks)

        # Final 1x1 to ensure we return to the original input channel count if needed
        last_out = rev_channels[-1]
        if last_out != in_channels:
            self.final = nn.Conv1d(last_out, in_channels, kernel_size=1, bias=True)
        else:
            self.final = nn.Identity()

    def encode(self, x):
        for blk in self.encoder:
            x = blk(x)
        return x

    def decode(self, z):
        for blk in self.decoder:
            z = blk(z)
        z = self.final(z)
        return z

    def forward(self, x):
        z = self.encode(x)
        y = self.decode(z)
        return y, z

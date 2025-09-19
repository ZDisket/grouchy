import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm as apply_weight_norm
from quantizer import FSQ, ResidualFSQ, GroupedResidualFSQ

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


class ChannelAttention1d(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        # Shared MLP implemented with 1x1 convs (works for any T)
        self.mlp = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

    def forward(self, x):
        # x: [B, C, T]
        avg = self.avg_pool(x)          # [B, C, 1]
        mx  = self.max_pool(x)          # [B, C, 1]
        att = torch.sigmoid(self.mlp(avg) + self.mlp(mx))  # [B, C, 1]
        return x * att                  # broadcast along T


class SpatialAttention1d(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv1d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x):
        # x: [B, C, T]
        mean_map = torch.mean(x, dim=1, keepdim=True)           # [B, 1, T]
        max_map, _ = torch.max(x, dim=1, keepdim=True)          # [B, 1, T]
        m = torch.cat([mean_map, max_map], dim=1)               # [B, 2, T]
        att = torch.sigmoid(self.conv(m))                       # [B, 1, T]
        return x * att


class CBAM1d(nn.Module):
    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super().__init__()
        self.ca = ChannelAttention1d(channels, reduction=reduction)
        self.sa = SpatialAttention1d(kernel_size=spatial_kernel)

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x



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


def _output_size_1d(input_size, kernel_size, stride, dilation, padding):
    # Calculate output size for conv1d: https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html
    return (input_size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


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
      - kernel_size, dilation, and padding can be either single values or 2-element lists.
        If lists, the first element is used for the first conv layer and the second for the second.
    """

    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,  # if negative -> transposed conv with abs(stride)
            padding=None,  # if None, set to "same" for stride=1
            dilation=1,
            groups=1,
            bias=True,
            padding_mode="zeros",  # only used for Conv1d
            activation="snake",
            norm="none",  # 'none' | 'weight' | 'layer' | 'group'
            num_groups=8,
            post_add_activation=True,  # apply activation after residual addition
            output_padding=None  # only for transposed conv; None -> 0
    ):
        super().__init__()

        # Handle 2-element lists for kernel_size, dilation, and padding
        if isinstance(kernel_size, (list, tuple)):
            if len(kernel_size) != 2:
                raise ValueError("kernel_size must be a single value or a 2-element list/tuple")
            kernel_size1, kernel_size2 = kernel_size
        else:
            kernel_size1 = kernel_size2 = kernel_size

        if isinstance(dilation, (list, tuple)):
            if len(dilation) != 2:
                raise ValueError("dilation must be a single value or a 2-element list/tuple")
            dilation1, dilation2 = dilation
        else:
            dilation1 = dilation2 = dilation

        # Handle padding - special case when it's None
        if padding is None:
            # Calculate "same" padding for each conv layer separately
            padding1 = _same_padding_1d(kernel_size1, dilation1)
            padding2 = _same_padding_1d(kernel_size2, dilation2)
        elif isinstance(padding, (list, tuple)):
            if len(padding) != 2:
                raise ValueError("padding must be None, a single value, or a 2-element list/tuple")
            padding1, padding2 = padding
        else:
            padding1 = padding2 = padding

        self.is_transposed = stride < 0
        self.stride = abs(int(stride))
        if self.stride == 0:
            raise ValueError("stride cannot be 0")

        print(
            f"block S{stride}, K{kernel_size1} , {kernel_size2}, D {dilation1}, {dilation2}, CH {in_channels}, {out_channels}")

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
                kernel_size=kernel_size1, stride=self.stride,
                padding=padding1, output_padding=(0 if output_padding is None else output_padding),
                dilation=dilation1, groups=groups, bias=bias
            )
        else:
            self.conv1 = nn.Conv1d(
                in_channels, out_channels,
                kernel_size=kernel_size1, stride=self.stride,
                padding=padding1, dilation=dilation1, groups=groups,
                bias=bias, padding_mode=padding_mode
            )

        # Second conv is always stride=1 and same type as the down/up direction
        if self.is_transposed:
            self.conv2 = nn.ConvTranspose1d(
                out_channels, out_channels,
                kernel_size=kernel_size2, stride=1,
                padding=padding2, output_padding=0,
                dilation=dilation2, groups=groups, bias=bias
            )
        else:
            self.conv2 = nn.Conv1d(
                out_channels, out_channels,
                kernel_size=kernel_size2, stride=1,
                padding=padding2, dilation=dilation2, groups=groups,
                bias=bias, padding_mode=padding_mode
            )

        # Normalizations
        self.norm1 = _norm_1d(self.norm_kind, out_channels, num_groups)
        self.norm2 = _norm_1d(self.norm_kind, out_channels, num_groups)

        # Weight norm wrapping (replaces separate norm)
        if self.norm_kind == "weight":
            self.conv1 = apply_weight_norm(self.conv1)
            self.conv2 = apply_weight_norm(self.conv2)

        self.cbam = CBAM1d(out_channels)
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

        y = self.cbam(y)

        # Handle size mismatch between main path and skip connection
        if y.shape != identity.shape:
            # If there's a size mismatch, we need to adjust the skip connection
            # This can happen when using different kernel sizes/dilations
            # We'll use adaptive pooling to match dimensions exactly
            if y.shape[2] != identity.shape[2]:
                identity = F.adaptive_avg_pool1d(identity, y.shape[2])

        y = y + identity
        y = self.act2(y)
        return y

class Transpose1D(nn.Module):
    """
    Transposes the last two dimensions of the input tensor.
    Useful for converting (N, C, L) to (N, L, C) or vice-versa
    for modules that expect a different dimension order.
    """
    def forward(self, x):
        return x.transpose(1, 2)

class DownProjSE(nn.Module):
    """
    For one group:
      x_g: [B, Cg, L]  ->  proj: [B, L, Dq]
      Gate g: [B, L, Dq] computed from per-frame stats of x_g
      y = proj * g
    Notes:
      - Dq is your FSQ input dim (e.g., 4)
      - Uses per-frame squeeze over channels (mean + optional std), then MLP -> sigmoid gate
      - Last linear in proj is zero-initialized so it starts near identity (via gate ~1)
    """
    def __init__(self, group_dim, dq=4, gate_hidden=16, use_std=True):
        super().__init__()
        self.use_std = use_std
        in_gate = 2 if use_std else 1

        # Projection: [B, L, Cg] -> [B, L, Dq]
        self.proj = nn.Linear(group_dim, dq, bias=True)

        # Gate MLP: per-frame descriptor -> [B, L, Dq] sigmoid
        self.gate_mlp = nn.Sequential(
            nn.Linear(in_gate, gate_hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(gate_hidden, dq, bias=True),
            nn.Sigmoid()
        )

        # Init: make proj start gentle; set gate bias to output ~0.9–1.0
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        with torch.no_grad():
            # bias last gate layer toward slightly >0 (sigmoid ~0.9)
            last = self.gate_mlp[-2]  # Linear to Dq
            last.bias.fill_(2.0)      # sigmoid(2) ~ 0.88

    def forward(self, xg):
        # xg: [B, Cg, L]
        B, Cg, L = xg.shape

        # Per-frame descriptors from xg (squeeze over channels)
        # mean: [B, L, 1], std: [B, L, 1]
        x_lc = xg.transpose(1, 2)              # [B, L, Cg]
        m = x_lc.mean(dim=-1, keepdim=True)    # [B, L, 1]
        if self.use_std:
            v = x_lc.var(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-8).sqrt()
            d = torch.cat([m, v], dim=-1)      # [B, L, 2]
        else:
            d = m                               # [B, L, 1]

        # Down-projection
        proj = self.proj(x_lc)                 # [B, L, Dq]

        # Gate
        g = self.gate_mlp(d)                   # [B, L, Dq]

        # Apply gate
        y = proj * g                           # [B, L, Dq]
        return y





class Autoencoder1D(nn.Module):
    """
    Stacks ResidualBlock1D layers into an encoder/decoder.
    - channels: list of channel sizes for each stage. Length N+1.
      Block i maps channels[i] -> channels[i+1].
    - strides, kernel_sizes, dilations: lists of length N (encoder).
      kernel_sizes and dilations can be either single values or 2-element lists.
      If 2-element lists, the first element is used for the first conv layer and
      the second for the second conv layer in each ResidualBlock1D.
    - Decoder uses the SAME lists but reversed. Strides are negated on the
      decoder side so that downsampling in the encoder becomes upsampling in the decoder.
      (If a stride is 1, it remains 1.)
    - Optionally provide decoder_output_paddings (list of length N, used reversed)
      to fine-tune output lengths of ConvTranspose1d in the decoder blocks.
    """

    def __init__(
            self,
            in_channels,
            channels,  # e.g. [64, 128, 256]
            strides,  # len N
            kernel_sizes,  # len N
            dilations,  # len N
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
        n = len(channels)
        for lst, name in [(strides, "strides"), (kernel_sizes, "kernel_sizes"), (dilations, "dilations")]:
            assert len(lst) == n, f"Length of %s must be len(channels)-1, got {name}" % name

        channels += [channels[-1]] # otherwise channels[i + 1] goes out of range on the last block.

        if decoder_output_paddings is not None:
            assert len(decoder_output_paddings) == n, "decoder_output_paddings must match number of stages"

        self.in_proj = nn.Conv1d(in_channels, channels[0], kernel_size=1, bias=True)

        # ------- Encoder -------
        enc_blocks = []
        for i in range(n):
            c_in = channels[i]
            c_out = channels[i + 1]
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
                    padding=None,  # "same" when stride=1 via helper in block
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
        rev_channels = list(channels[::-1])  # maps back to channels[0]
        rev_strides = list(strides[::-1])
        rev_kernels = list(kernel_sizes[::-1])
        rev_dils = list(dilations[::-1])
        rev_outpads = list(decoder_output_paddings[::-1]) if decoder_output_paddings is not None else [None] * n

        for i in range(n):
            c_in = rev_channels[i]
            c_out = rev_channels[i + 1]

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
        self.quant_levels = [8, 5, 5, 5]
        self.n_quant_levels = len(self.quant_levels)
        self.n_codebooks = 4
        self.groups = self.n_codebooks
        self.use_pre_mixer = False

        Cfinal = channels[-1]
        assert Cfinal % self.groups == 0, "Final channel dim must be divisible by number of groups."
        self.group_dim = Cfinal // self.groups

        if self.use_pre_mixer:
            self.pre_q_mixer = nn.Conv1d(Cfinal, Cfinal, kernel_size=3, bias=True, padding=1)
            self.pre_q_mixer = apply_weight_norm(self.pre_q_mixer)
            self.pre_q_snake = Snake1d(Cfinal)

            self.post_q_mixer = nn.Conv1d(Cfinal, Cfinal, kernel_size=3, bias=True, padding=1)
            self.post_q_mixer = apply_weight_norm(self.post_q_mixer)
            self.post_q_snake = Snake1d(Cfinal)

        # Per-group projections and FSQs
        self.q_in_projs = nn.ModuleList([
            nn.Sequential(Transpose1D(), nn.Linear(self.group_dim, self.n_quant_levels, bias=True))
            for _ in range(self.groups)
        ])
        self.quantizers = nn.ModuleList([
            FSQ(levels=self.quant_levels)
            for _ in range(self.groups)
        ])
        # Project back to original per-group channel size, then transpose to [B, Cg, L]
        self.q_out_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(self.n_quant_levels, self.group_dim, bias=True), Transpose1D())
            for _ in range(self.groups)
        ])

        # nn.Linear is faster than Conv1d with kernel_size = 1
       # self.q_in_proj = nn.Sequential(Transpose1D(),
          #                             nn.Linear(channels[-1], self.n_quant_levels, bias=True))

        #self.quantizer = FSQ(levels=self.quant_levels)

        #self.q_out_proj = nn.Sequential(nn.Linear(self.n_quant_levels, rev_channels[0], bias=True),
         #                               Transpose1D())


        # Final 1x1 to ensure we return to the original input channel count if needed
        last_out = rev_channels[-1]
        if last_out != in_channels:
            self.final = nn.Conv1d(last_out, in_channels, kernel_size=1, bias=True)
        else:
            self.final = nn.Identity()

    def quantize(self, x):
        """
        Grouped quantize/dequantize.
        x: [B, Cfinal, L] from encoder
        returns:
            x_q:     [B, Cfinal, L] (same shape)
            indices: list of length G, each [B, L] or [B, L, ...] depending on FSQ
        """
        if self.use_pre_mixer:
            x = self.pre_q_mixer(x)
            x = self.pre_q_snake(x)


        # Split channels into G groups: each chunk [B, Cg, L]
        chunks = torch.chunk(x, self.groups, dim=1)

        q_chunks = []
        all_indices = []

        for g in range(self.groups):
            zg = chunks[g]  # [B, Cg, L]
            zg = self.q_in_projs[g](zg)  # [B, L, Dq] via Transpose1D + Linear

            qg, idx = self.quantizers[g](zg)  # qg: [B, L, Dq], idx: FSQ code indices
            qg = self.q_out_projs[g](qg)  # [B, Cg, L]

            q_chunks.append(qg)
            all_indices.append(idx)

        x_q = torch.cat(q_chunks, dim=1)  # [B, Cfinal, L]

        if self.use_pre_mixer:
            x_q = self.post_q_mixer(x_q)
            x_q = self.post_q_snake(x_q)


        return x_q, all_indices

    def encode(self, x):
        x = self.in_proj(x)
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

        z, _ = self.quantize(z)

        y = self.decode(z)
        return y, z

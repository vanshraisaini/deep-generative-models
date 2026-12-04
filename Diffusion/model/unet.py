import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbedding(nn.Module):
    """Timestep t -> sinusoidal features -> MLP, so the network knows the noise level."""

    def __init__(self, base_dim, emb_dim, device, dtype):
        super().__init__()
        self.base_dim = base_dim
        self.mlp = nn.Sequential(
            nn.Linear(base_dim, emb_dim, device=device, dtype=dtype),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim, device=device, dtype=dtype),
        )

    def forward(self, t):
        # t: (B,) integer timesteps
        half = self.base_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)  # (half,)
        args = t.float()[:, None] * freqs[None, :]                                         # (B, half)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)                         # (B, base_dim)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))                                  # (B, emb_dim)


class ResBlock(nn.Module):
    """GroupNorm -> SiLU -> conv, twice, with the time embedding added in between."""

    def __init__(self, i, o, emb_dim, dropout, device, dtype):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, i, device=device, dtype=dtype)
        self.conv1 = nn.Conv2d(i, o, kernel_size=3, padding=1, device=device, dtype=dtype)
        self.time_proj = nn.Linear(emb_dim, o, device=device, dtype=dtype)
        self.norm2 = nn.GroupNorm(32, o, device=device, dtype=dtype)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(o, o, kernel_size=3, padding=1, device=device, dtype=dtype)
        # 1x1 conv on the residual path only when the channel count changes
        self.skip = nn.Conv2d(i, o, kernel_size=1, device=device, dtype=dtype) if i != o else nn.Identity()

    def forward(self, x, emb):
        # x: (B, i, H, W), emb: (B, emb_dim)
        h = self.conv1(F.silu(self.norm1(x)))                 # (B, o, H, W)
        h = h + self.time_proj(F.silu(emb))[:, :, None, None]  # per-channel bias from t
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))   # (B, o, H, W)
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Multi-head self-attention over all pixels (only used at low resolution, it is O(HW^2))."""

    def __init__(self, c, num_heads, device, dtype):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(32, c, device=device, dtype=dtype)
        self.qkv = nn.Conv2d(c, 3 * c, kernel_size=1, device=device, dtype=dtype)
        self.proj = nn.Conv2d(c, c, kernel_size=1, device=device, dtype=dtype)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x))                                             # (B, 3C, H, W)
        qkv = qkv.reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        q, k, v = qkv.permute(1, 0, 2, 4, 3)                                     # each (B, heads, HW, C/heads)
        out = F.scaled_dot_product_attention(q, k, v)                            # (B, heads, HW, C/heads)
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        return x + self.proj(out)


class Block(nn.Module):
    """ResBlock, optionally followed by self-attention."""

    def __init__(self, i, o, emb_dim, dropout, use_attention, device, dtype):
        super().__init__()
        self.res = ResBlock(i, o, emb_dim, dropout, device, dtype)
        self.attention = SelfAttention(o, 4, device, dtype) if use_attention else nn.Identity()

    def forward(self, x, emb):
        return self.attention(self.res(x, emb))


class UNet(nn.Module):
    """Predicts the noise eps that was added to x_t at timestep t."""

    def __init__(self, device, dtype, base_channels=64, channel_mults=(1, 2, 4, 4),
                 num_res_blocks=2, attention_levels=(3,), dropout=0.1):
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.dropout = dropout
        emb_dim = 4 * base_channels
        self.emb_dim = emb_dim

        self.time_embedding = TimeEmbedding(base_channels, emb_dim, device, dtype)
        self.input_conv = nn.Conv2d(3, base_channels, kernel_size=3, padding=1, device=device, dtype=dtype)

        # Input Image Size: (B, 3, 128, 128). With the defaults:
        #   level 0: (B, 64, 128, 128)   level 1: (B, 128, 64, 64)
        #   level 2: (B, 256, 32, 32)    level 3: (B, 256, 16, 16) + attention
        self.down_blocks = nn.ModuleList()
        skip_channels = [base_channels]       # channels of every tensor saved for the up path
        ch = base_channels
        for level, mult in enumerate(channel_mults):
            for _ in range(num_res_blocks):
                self.down_blocks.append(self.block(ch, base_channels * mult, level in attention_levels))
                ch = base_channels * mult
                skip_channels.append(ch)
            if level != len(channel_mults) - 1:
                self.down_blocks.append(self.down(ch))   # halve H and W
                skip_channels.append(ch)

        self.middle = nn.ModuleList([
            self.block(ch, ch, use_attention=True),
            self.block(ch, ch, use_attention=False),
        ])

        # up path mirrors the down path; each block also takes one saved skip tensor
        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mults))):
            for _ in range(num_res_blocks + 1):
                self.up_blocks.append(self.block(ch + skip_channels.pop(), base_channels * mult,
                                                 level in attention_levels))
                ch = base_channels * mult
            if level != 0:
                self.up_blocks.append(self.up(ch))       # double H and W

        self.output = nn.Sequential(
            nn.GroupNorm(32, ch, device=device, dtype=dtype),
            nn.SiLU(),
            nn.Conv2d(ch, 3, kernel_size=3, padding=1, device=device, dtype=dtype),  # (B, 3, 128, 128)
        )
        # start by predicting eps = 0, keeps the first steps of training stable
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, x, t):
        # x: (B, 3, H, W) noisy images, t: (B,) timesteps
        emb = self.time_embedding(t)          # (B, emb_dim)

        h = self.input_conv(x)                # (B, 64, H, W)
        skips = [h]
        for layer in self.down_blocks:
            h = layer(h, emb) if isinstance(layer, Block) else layer(h)
            skips.append(h)

        for layer in self.middle:
            h = layer(h, emb)

        for layer in self.up_blocks:
            if isinstance(layer, Block):
                h = layer(torch.cat([h, skips.pop()], dim=1), emb)
            else:
                h = layer(h)

        return self.output(h)                 # (B, 3, H, W) predicted noise, no Tanh

    def block(self, i, o, use_attention):
        return Block(i, o, self.emb_dim, self.dropout, use_attention, self.device, self.dtype)

    def down(self, c):
        # same strided conv as the HW1 encoder / HW2 discriminator
        return nn.Conv2d(c, c, kernel_size=4, stride=2, padding=1, device=self.device, dtype=self.dtype)

    def up(self, c):
        # nearest upsample + 3x3 conv, as in the HW1 decoder / HW2 generator (no checkerboard artifacts)
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c, c, kernel_size=3, padding=1, device=self.device, dtype=self.dtype),
        )


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    unet = UNet(device=dev, dtype=torch.float32)
    x = torch.randn(4, 3, 128, 128, device=dev)
    t = torch.randint(0, 1000, (4,), device=dev)
    with torch.no_grad():
        out = unet(x, t)
    print("Output Shape:", out.shape)
    print("Params (M):", sum(p.numel() for p in unet.parameters()) / 1e6)

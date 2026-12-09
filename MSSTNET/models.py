"""MSSTNet: A Multi-Scale Spatio-Temporal CNN-Transformer Network for Dynamic
Facial Expression Recognition (Wang, Kang, Ding, Nakagawa, Ren -- arXiv:2404.08433).

Faithful PyTorch re-implementation of the architecture described in the paper:
  - a ResNet-18 CNN backbone producing four spatial scales per frame
    (T x 64 x H/4 x W/4, T x 128 x H/8 x W/8, T x 256 x H/16 x W/16,
     T x 512 x H/32 x W/32), Fig. 2 "Visual Feature Extraction",
  - a Multi-scale Embedding Layer (MELayer, Sec. 2.1 / Eq. 1) that cuts every
    scale into N non-overlapping P x P patches, linearly maps each flattened
    patch (R^{P^2 d} -> R^D) and adds a learnable *temporal* positional
    embedding (no spatial positional embedding: the T-Former only attends over
    time, so the token identity of a region is already fixed),
  - three Temporal Transformers (T-Former, Sec. 2.2 / Eq. 2-8), each made of L
    pre-norm encoder blocks whose multi-head self-attention runs *only* along
    the temporal axis, chained so that the multi-scale spatial information is
    progressively integrated:
        h1 = TFormer1(z1)
        h2 = TFormer2(h1 + z2)
        h3 = TFormer3(h2 + z3)
        h  = h3 + z4
  - temporal + spatial averaging of the last block output followed by a single
    FC layer (Eq. 9).

The model consumes video clips of shape (B, T, 3, H0, W0).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


class MultiScaleResNet(nn.Module):
    """ResNet-18 backbone exposing the four intermediate scales used by MSSTNet."""

    out_channels = (64, 128, 256, 512)

    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

    def forward(self, x):
        # x: (B*T, 3, H0, W0)
        x = self.stem(x)
        f1 = self.layer1(x)   # (B*T, 64, H0/4, W0/4)
        f2 = self.layer2(f1)  # (B*T, 128, H0/8, W0/8)
        f3 = self.layer3(f2)  # (B*T, 256, H0/16, W0/16)
        f4 = self.layer4(f3)  # (B*T, 512, H0/32, W0/32)
        return f1, f2, f3, f4


class MELayer(nn.Module):
    """Multi-scale Embedding Layer, Sec. 2.1.

    A feature map F in R^{T x d x H' x W'} is split into N non-overlapping
    patches of size P x P (P^2 = H'W'/N), each flattened patch x_(p,t) in
    R^{P^2 d} is linearly mapped by E in R^{D x P^2 d} and shifted by the
    learnable temporal positional embedding e^pos_t (Eq. 1).  The linear map is
    implemented as a Conv2d with kernel_size = stride = P, which is exactly the
    matrix product E x_(p,t) applied to every patch.
    """

    def __init__(self, in_channels, feat_size, num_patches, embed_dim, num_frames):
        super().__init__()
        self.grid = int(round(math.sqrt(num_patches)))
        if self.grid * self.grid != num_patches:
            raise ValueError("num_patches must be a perfect square (N = grid^2)")
        self.patch_size = max(1, math.ceil(feat_size / self.grid))
        self.target_size = self.grid * self.patch_size

        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=self.patch_size, stride=self.patch_size,
        )
        self.temporal_pos = nn.Parameter(torch.zeros(1, 1, num_frames, embed_dim))
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)

    def _positional_embedding(self, t):
        pos = self.temporal_pos  # (1, 1, T0, D)
        if pos.shape[2] == t:
            return pos
        pos = pos.squeeze(0).permute(0, 2, 1)  # (1, D, T0)
        pos = F.interpolate(pos, size=t, mode="linear", align_corners=False)
        return pos.permute(0, 2, 1).unsqueeze(0)  # (1, 1, T, D)

    def forward(self, f, num_frames):
        # f: (B*T, d, H', W')
        bt, _, h, w = f.shape
        pad_h = max(0, self.target_size - h)
        pad_w = max(0, self.target_size - w)
        if pad_h or pad_w:
            f = F.pad(f, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))

        z = self.proj(f)  # (B*T, D, grid, grid)
        if z.shape[-2] != self.grid or z.shape[-1] != self.grid:
            z = F.adaptive_avg_pool2d(z, (self.grid, self.grid))

        d = z.shape[1]
        z = z.flatten(2)  # (B*T, D, N)
        b = bt // num_frames
        z = z.view(b, num_frames, d, -1).permute(0, 3, 1, 2)  # (B, N, T, D)
        return z + self._positional_embedding(num_frames)  # Eq. (1)


class TemporalAttention(nn.Module):
    """Eq. (2)-(7): multi-head self-attention computed exclusively over the
    temporal dimension, i.e. every spatial patch index p attends to itself
    across the T frames."""

    def __init__(self, dim, num_heads, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads  # D_h = D / A
        self.scale = self.head_dim ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        # x: (B*N, T, D)
        bn, t, d = x.shape
        h = self.norm(x)  # LN(z^(l-1))
        qkv = self.qkv(h).view(bn, t, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B*N, A, T, D_h)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B*N, A, T, T), Eq. (5)
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(bn, t, d)  # Eq. (6) + head concat
        return x + self.proj_drop(self.proj(out))  # Eq. (7)


class Mlp(nn.Module):
    def __init__(self, dim, hidden_dim, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class TFormerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0, attn_drop=0.0):
        super().__init__()
        self.attn = TemporalAttention(dim, num_heads, attn_drop=attn_drop, proj_drop=drop)
        self.norm = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x):
        # x: (B*N, T, D)
        x = self.attn(x)                      # Eq. (7)
        return x + self.mlp(self.norm(x))     # Eq. (8)


class TFormer(nn.Module):
    """Temporal Transformer, Sec. 2.2: a stack of L encoder blocks.  depth = 0
    turns the stage into an identity, which reproduces the ablation of Table 1."""

    def __init__(self, dim, num_heads, depth, mlp_ratio=4.0, drop=0.0, attn_drop=0.0):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                TFormerBlock(dim, num_heads, mlp_ratio=mlp_ratio, drop=drop, attn_drop=attn_drop)
                for _ in range(depth)
            ]
        )

    def forward(self, x):
        # x: (B, N, T, D)
        if not self.blocks:
            return x
        b, n, t, d = x.shape
        x = x.reshape(b * n, t, d)
        for block in self.blocks:
            x = block(x)
        return x.reshape(b, n, t, d)


class MSSTNet(nn.Module):
    def __init__(
        self,
        num_classes=7,
        num_frames=16,
        img_size=112,
        embed_dim=768,
        num_patches=16,
        num_heads=8,
        tformer_depths=(2, 2, 2),
        mlp_ratio=4.0,
        drop=0.0,
        attn_drop=0.0,
        pretrained_backbone=True,
    ):
        super().__init__()
        if len(tformer_depths) != 3:
            raise ValueError("MSSTNet chains exactly three T-Formers")
        self.num_frames = num_frames
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.num_patches = num_patches

        self.backbone = MultiScaleResNet(pretrained=pretrained_backbone)

        was_training = self.backbone.training
        self.backbone.eval()  # do not pollute the pretrained BatchNorm statistics
        with torch.no_grad():
            probe = self.backbone(torch.zeros(1, 3, img_size, img_size))
        self.backbone.train(was_training)
        self.feat_sizes = [int(p.shape[-1]) for p in probe]  # e.g. [28, 14, 7, 4]

        self.me_layers = nn.ModuleList(
            [
                MELayer(c, s, num_patches, embed_dim, num_frames)
                for c, s in zip(self.backbone.out_channels, self.feat_sizes)
            ]
        )
        self.t_formers = nn.ModuleList(
            [
                TFormer(embed_dim, num_heads, depth, mlp_ratio=mlp_ratio,
                        drop=drop, attn_drop=attn_drop)
                for depth in tformer_depths
            ]
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        modules = [*self.me_layers, *self.t_formers, self.norm, self.head]
        for module in modules:
            for m in module.modules():
                if isinstance(m, (nn.Linear, nn.Conv2d)):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    def forward_features(self, x):
        # x: (B, T, 3, H0, W0)
        b, t = x.shape[0], x.shape[1]
        feats = self.backbone(x.flatten(0, 1))
        z = [me(f, t) for me, f in zip(self.me_layers, feats)]  # 4 x (B, N, T, D)

        h = z[0]
        for i, t_former in enumerate(self.t_formers):
            h = t_former(h)     # (B, N, T, D)
            h = h + z[i + 1]    # multi-scale integration between the T-Formers
        return self.norm(h.mean(dim=(1, 2)))  # z_bar in R^D, Eq. (9)

    def forward(self, x, labels=None):
        # x: (B, T, 3, H0, W0); a single image (B, 3, H0, W0) is repeated T times
        if x.dim() == 4:
            x = x.unsqueeze(1).expand(-1, self.num_frames, -1, -1, -1)
        z_bar = self.forward_features(x)
        logits = self.head(z_bar)  # Eq. (9)

        if labels is not None:
            loss = F.cross_entropy(logits, labels)
            return torch.argmax(logits, dim=1), logits, loss
        return torch.argmax(logits, dim=1), logits


def get_model(num_classes=7, num_frames=16, **kwargs):
    return MSSTNet(num_classes=num_classes, num_frames=num_frames, **kwargs)

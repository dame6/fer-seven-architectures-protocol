"""LOGO-Former: Local-Global Spatio-Temporal Transformer for Dynamic Facial
Expression Recognition (Ma, Sun, Li -- arXiv:2305.03343).

Faithful PyTorch re-implementation of the architecture described in the paper:
  - CNN backbone (ResNet18) producing frame-level feature maps,
  - 1x1 convolutional projection + learnable spatial / temporal positional
    embeddings + prepended [CLS] temporal slice,
  - N LOGO blocks = Multi-Head Local Attention (Eq. 1) followed by Multi-Head
    Global Attention (Eq. 3-6) and an MLP (Eq. 7),
  - a single FC layer on the classification token X^N_(0,0) (Eq. 10),
  - the compact loss regularization term (Eq. 11-12).

The model consumes video clips of shape (B, F, 3, H0, W0).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


def _fit_window(size, window):
    window = max(1, min(int(window), int(size)))
    while size % window != 0:
        window -= 1
    return window


def compact_loss_regularization(logits, targets):
    """Eq. (11)-(12): symmetric KL divergence between the uniform distribution
    over the C-1 non-target classes and the non-target prediction distribution."""
    b, c = logits.shape
    if c < 3:
        return logits.new_zeros(())
    one_hot = F.one_hot(targets, c).bool()
    non_target = logits.masked_select(~one_hot).view(b, c - 1)  # (B, C-1)
    log_p = F.log_softmax(non_target, dim=1)
    p = log_p.exp()
    log_u = -math.log(c - 1)
    kl_u_p = (log_u - log_p).mean(dim=1)
    kl_p_u = (p * (log_p - log_u)).sum(dim=1)
    return (kl_u_p + kl_p_u).mean()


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


class MultiHeadLocalAttention(nn.Module):
    """Eq. (1)-(2): self-attention restricted to non-overlapping spatio-temporal
    windows of size (ft, wh, ww), complexity O(F*H*W*ft*wh*ww)."""

    def __init__(self, dim, num_heads, window_size, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.ft, self.wh, self.ww = window_size

        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, h, w):
        # x: (B, F, S, D) with S = h * w
        b, f, s, d = x.shape
        ft, wh, ww = self.ft, self.wh, self.ww
        nt, nh, nw = f // ft, h // wh, w // ww
        n_win = nt * nh * nw
        n_tok = ft * wh * ww

        shortcut = x
        x = self.norm(x)
        x = x.view(b, nt, ft, nh, wh, nw, ww, d)
        # (B, nt, nh, nw, ft, wh, ww, D) -> one window per row
        x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(b * n_win, n_tok, d)

        qkv = self.qkv(x).view(b * n_win, n_tok, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B*n_win, heads, n_tok, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B*n_win, heads, n_tok, n_tok)
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(b * n_win, n_tok, d)
        x = self.proj_drop(self.proj(x))

        x = x.view(b, nt, nh, nw, ft, wh, ww, d)
        x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(b, f, s, d)
        return shortcut + x


class MultiHeadGlobalAttention(nn.Module):
    """Eq. (3)-(6): every token queries window-level tokens obtained by
    window-wise pooling of the feature map, complexity O((F*H*W)^2 / (ft*wh*ww))."""

    def __init__(self, dim, num_heads, window_size, pool_mode="avg",
                 attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        if pool_mode == "conv":
            self.pool = nn.Conv3d(dim, dim, kernel_size=window_size,
                                  stride=window_size, groups=dim)
        else:
            self.pool = nn.AvgPool3d(kernel_size=window_size, stride=window_size)

    def forward(self, x, video, h, w):
        # x: (B, T, S, D) queries including the [CLS] slice; video: (B, F, S, D)
        b, t, s, d = x.shape
        f = video.shape[1]

        q = self.to_q(self.norm_q(x)).reshape(b, t * s, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)  # (B, heads, T*S, head_dim)

        kv = video.reshape(b, f, h, w, d).permute(0, 4, 1, 2, 3)  # (B, D, F, h, w)
        kv = self.pool(kv)  # (B, D, nt, nh, nw)
        kv = kv.flatten(2).transpose(1, 2)  # (B, n_kv, D)
        kv = self.norm_kv(kv)
        n_kv = kv.shape[1]

        k = self.to_k(kv).reshape(b, n_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(kv).reshape(b, n_kv, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, heads, T*S, n_kv)
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(b, t * s, d)
        out = self.proj_drop(self.proj(out)).view(b, t, s, d)
        return x + out


class LogoBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size, mlp_ratio=4.0,
                 pool_mode="avg", drop=0.0, attn_drop=0.0):
        super().__init__()
        self.local_attn = MultiHeadLocalAttention(
            dim, num_heads, window_size, attn_drop=attn_drop, proj_drop=drop
        )
        self.global_attn = MultiHeadGlobalAttention(
            dim, num_heads, window_size, pool_mode=pool_mode,
            attn_drop=attn_drop, proj_drop=drop
        )
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x, h, w):
        # x: (B, T, S, D) with T = F + 1, the [CLS] slice is x[:, :1]
        cls_tokens, video = x[:, :1], x[:, 1:]
        video = self.local_attn(video, h, w)  # Eq. (1)
        y = torch.cat([cls_tokens, video], dim=1)  # (B, T, S, D)
        y = self.global_attn(y, video, h, w)  # Eq. (6)
        return y + self.mlp(self.norm_mlp(y))  # Eq. (7)


class LOGOFormer(nn.Module):
    def __init__(
        self,
        num_classes=7,
        num_frames=16,
        img_size=112,
        embed_dim=512,
        depth=4,
        num_heads=8,
        mlp_ratio=4.0,
        temporal_window=4,
        spatial_window=2,
        pool_mode="avg",
        drop=0.0,
        attn_drop=0.0,
        lambda_reg=1.0,
        pretrained_backbone=True,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.lambda_reg = lambda_reg

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        backbone = resnet18(weights=weights)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        backbone_dim = 512

        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            probe = self.backbone(torch.zeros(1, 3, img_size, img_size))
        self.backbone.train(was_training)
        self.feat_h, self.feat_w = int(probe.shape[2]), int(probe.shape[3])
        self.num_spatial = self.feat_h * self.feat_w

        ft = _fit_window(num_frames, temporal_window)
        wh = _fit_window(self.feat_h, spatial_window)
        ww = _fit_window(self.feat_w, spatial_window)
        self.window_size = (ft, wh, ww)

        self.proj = nn.Conv2d(backbone_dim, embed_dim, kernel_size=1)
        self.spatial_pos = nn.Parameter(torch.zeros(1, 1, self.num_spatial, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))
        self.temporal_pos = nn.Parameter(torch.zeros(1, num_frames + 1, 1, embed_dim))
        self.pos_drop = nn.Dropout(drop)

        self.blocks = nn.ModuleList(
            [
                LogoBlock(embed_dim, num_heads, self.window_size, mlp_ratio=mlp_ratio,
                          pool_mode=pool_mode, drop=drop, attn_drop=attn_drop)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.spatial_pos, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self._init_transformer_weights()

    def _init_transformer_weights(self):
        modules = [self.proj, *self.blocks, self.norm, self.head]
        for module in modules:
            for m in module.modules():
                if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv3d)):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    def forward_features(self, x):
        # x: (B, F, 3, H0, W0)
        b, f = x.shape[0], x.shape[1]
        x = x.flatten(0, 1)  # (B*F, 3, H0, W0)
        x = self.backbone(x)  # (B*F, 512, h, w)
        x = self.proj(x)  # (B*F, D, h, w)
        x = x.flatten(2).transpose(1, 2)  # (B*F, S, D)
        x = x.reshape(b, f, self.num_spatial, self.embed_dim)  # (B, F, S, D)

        x = x + self.spatial_pos
        cls_tokens = self.cls_token.expand(b, 1, self.num_spatial, self.embed_dim)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, F+1, S, D)
        x = self.pos_drop(x + self.temporal_pos)

        for block in self.blocks:
            x = block(x, self.feat_h, self.feat_w)
        return self.norm(x)  # (B, F+1, S, D)

    def forward(self, x, labels=None):
        # x: (B, F, 3, H0, W0)
        x = self.forward_features(x)
        logits = self.head(x[:, 0, 0])  # X^N_(0,0), Eq. (10)

        if labels is not None:
            loss = F.cross_entropy(logits, labels)
            loss = loss + self.lambda_reg * compact_loss_regularization(logits, labels)
            return torch.argmax(logits, dim=1), logits, loss
        return torch.argmax(logits, dim=1), logits


def get_model(num_classes=7, num_frames=16, **kwargs):
    return LOGOFormer(num_classes=num_classes, num_frames=num_frames, **kwargs)

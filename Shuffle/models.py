"""ShuffViT-DFER.

Faithful PyTorch re-implementation of:
    I. Saadi, D. W. Cunningham, A. Taleb-ahmed, A. Hadid, Y. El Hillali,
    "Shuffle Vision Transformer: Lightweight, Fast and Efficient Recognition
     of Driver's Facial Expression", arXiv:2409.03438v1, 2024.

The model is a dual transfer-learning architecture (Sec. II of the paper):
  * branch A : ShuffleNet V2 (1.0x) -> X = (X_1, ..., X_d)   [channel shuffle CNN]
  * branch B : EfficientViT-M2      -> Y = (Y_1, ..., Y_d)   [cascaded group attention ViT]
  * fusion   : Z = X (+) Y          (concatenation into a single feature vector)
  * head     : 3 FC layers, 2 BatchNorm, 2 ReLU, 2 Dropout (Sec. II-C)

Expected input: (B, 3, 224, 224).
"""

import itertools
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.hub import load_state_dict_from_url

# ---------------------------------------------------------------------------
# Branch A - ShuffleNet V2 (Ma et al., ECCV 2018)
# ---------------------------------------------------------------------------

SHUFFLENET_V2_URLS = {
    "0.5x": "https://download.pytorch.org/models/shufflenetv2_x0.5-f707e7126e.pth",
    "1.0x": "https://download.pytorch.org/models/shufflenetv2_x1-5666bf0f80.pth",
    "1.5x": "https://download.pytorch.org/models/shufflenetv2_x1_5-3c479a10.pth",
    "2.0x": "https://download.pytorch.org/models/shufflenetv2_x2_0-8be3c8ee.pth",
}

SHUFFLENET_V2_CFG = {
    #            stage repeats,  stage out channels
    "0.5x": ([4, 8, 4], [24, 48, 96, 192, 1024]),
    "1.0x": ([4, 8, 4], [24, 116, 232, 464, 1024]),
    "1.5x": ([4, 8, 4], [24, 176, 352, 704, 1024]),
    "2.0x": ([4, 8, 4], [24, 244, 488, 976, 2048]),
}


def channel_shuffle(x, groups):
    """Interleave channels across `groups` so that information flows between branches."""
    b, c, h, w = x.size()
    channels_per_group = c // groups
    x = x.view(b, groups, channels_per_group, h, w)  # (B, g, C/g, H, W)
    x = torch.transpose(x, 1, 2).contiguous()  # (B, C/g, g, H, W)
    x = x.view(b, c, h, w)  # (B, C, H, W)
    return x


class InvertedResidual(nn.Module):
    """ShuffleNet V2 unit: split -> transform -> concat -> channel shuffle."""

    def __init__(self, inp, oup, stride):
        super().__init__()
        if not 1 <= stride <= 3:
            raise ValueError("illegal stride value")
        self.stride = stride

        branch_features = oup // 2
        if self.stride == 1 and inp != branch_features << 1:
            raise ValueError(
                f"Invalid combination of stride {stride}, inp {inp} and oup {oup}"
            )

        if self.stride > 1:
            self.branch1 = nn.Sequential(
                nn.Conv2d(inp, inp, 3, self.stride, 1, groups=inp, bias=False),
                nn.BatchNorm2d(inp),
                nn.Conv2d(inp, branch_features, 1, 1, 0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.ReLU(inplace=True),
            )
        else:
            self.branch1 = nn.Sequential()

        self.branch2 = nn.Sequential(
            nn.Conv2d(
                inp if (self.stride > 1) else branch_features,
                branch_features,
                1,
                1,
                0,
                bias=False,
            ),
            nn.BatchNorm2d(branch_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                branch_features,
                branch_features,
                3,
                self.stride,
                1,
                groups=branch_features,
                bias=False,
            ),
            nn.BatchNorm2d(branch_features),
            nn.Conv2d(branch_features, branch_features, 1, 1, 0, bias=False),
            nn.BatchNorm2d(branch_features),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)  # channel split
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        return channel_shuffle(out, 2)


class ShuffleNetV2Features(nn.Module):
    """ShuffleNet V2 backbone without the ImageNet classifier.

    Module names follow torchvision so that ImageNet weights load as-is.
    224 -> conv1 112 -> maxpool 56 -> stage2 28 -> stage3 14 -> stage4 7 -> conv5 7.
    """

    def __init__(self, width="1.0x"):
        super().__init__()
        stages_repeats, stages_out_channels = SHUFFLENET_V2_CFG[width]
        self._stage_out_channels = stages_out_channels
        self.num_features = stages_out_channels[-1]

        input_channels = 3
        output_channels = stages_out_channels[0]
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, 2, 1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )
        input_channels = output_channels
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        stage_names = ["stage{}".format(i) for i in (2, 3, 4)]
        for name, repeats, output_channels in zip(
            stage_names, stages_repeats, stages_out_channels[1:]
        ):
            seq = [InvertedResidual(input_channels, output_channels, 2)]
            for _ in range(repeats - 1):
                seq.append(InvertedResidual(output_channels, output_channels, 1))
            setattr(self, name, nn.Sequential(*seq))
            input_channels = output_channels

        output_channels = stages_out_channels[-1]
        self.conv5 = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv1(x)  # (B, 24, 112, 112)
        x = self.maxpool(x)  # (B, 24, 56, 56)
        x = self.stage2(x)  # (B, 116, 28, 28)
        x = self.stage3(x)  # (B, 232, 14, 14)
        x = self.stage4(x)  # (B, 464, 7, 7)
        x = self.conv5(x)  # (B, 1024, 7, 7)
        return x.mean([2, 3])  # (B, 1024)


# ---------------------------------------------------------------------------
# Branch B - EfficientViT-M2 (Liu et al., CVPR 2023)
# ---------------------------------------------------------------------------


class Conv2dBN(nn.Sequential):
    def __init__(
        self, a, b, ks=1, stride=1, pad=0, dilation=1, groups=1, bn_weight_init=1
    ):
        super().__init__()
        self.add_module(
            "c", nn.Conv2d(a, b, ks, stride, pad, dilation, groups, bias=False)
        )
        self.add_module("bn", nn.BatchNorm2d(b))
        nn.init.constant_(self.bn.weight, bn_weight_init)
        nn.init.constant_(self.bn.bias, 0)


class SqueezeExcite(nn.Module):
    def __init__(self, channels, rd_ratio=0.25):
        super().__init__()
        rd_channels = max(1, int(round(channels * rd_ratio)))
        self.conv_reduce = nn.Conv2d(channels, rd_channels, 1, bias=True)
        self.act1 = nn.ReLU(inplace=True)
        self.conv_expand = nn.Conv2d(rd_channels, channels, 1, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x):
        x_se = x.mean((2, 3), keepdim=True)  # (B, C, 1, 1)
        x_se = self.conv_expand(self.act1(self.conv_reduce(x_se)))
        return x * self.gate(x_se)


class Residual(nn.Module):
    def __init__(self, m, drop=0.0):
        super().__init__()
        self.m = m
        self.drop = drop

    def forward(self, x):
        if self.training and self.drop > 0:
            mask = (
                torch.rand(x.size(0), 1, 1, 1, device=x.device)
                .ge_(self.drop)
                .div(1 - self.drop)
                .detach()
            )
            return x + self.m(x) * mask
        return x + self.m(x)


class FFN(nn.Module):
    def __init__(self, ed, h):
        super().__init__()
        self.pw1 = Conv2dBN(ed, h)
        self.act = nn.ReLU()
        self.pw2 = Conv2dBN(h, ed, bn_weight_init=0)

    def forward(self, x):
        return self.pw2(self.act(self.pw1(x)))


class PatchMerging(nn.Module):
    """Stride-2 inverted-bottleneck used between EfficientViT stages."""

    def __init__(self, dim, out_dim):
        super().__init__()
        hid_dim = int(dim * 4)
        self.conv1 = Conv2dBN(dim, hid_dim, 1, 1, 0)
        self.act = nn.ReLU()
        self.conv2 = Conv2dBN(hid_dim, hid_dim, 3, 2, 1, groups=hid_dim)
        self.se = SqueezeExcite(hid_dim, 0.25)
        self.conv3 = Conv2dBN(hid_dim, out_dim, 1, 1, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.act(x)
        x = self.conv2(x)  # (B, 4*dim, H/2, W/2)
        x = self.act(x)
        x = self.se(x)
        return self.conv3(x)  # (B, out_dim, H/2, W/2)


class CascadedGroupAttention(nn.Module):
    """Cascaded group attention: each head sees a different channel split, and the
    output of head i-1 is added to the input of head i."""

    def __init__(self, dim, key_dim, num_heads=8, attn_ratio=4, resolution=14,
                 kernels=(5, 5, 5, 5)):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.scale = key_dim**-0.5
        self.key_dim = key_dim
        self.d = int(attn_ratio * key_dim)
        self.attn_ratio = attn_ratio

        qkvs = []
        dws = []
        for i in range(num_heads):
            qkvs.append(Conv2dBN(dim // num_heads, self.key_dim * 2 + self.d))
            dws.append(
                Conv2dBN(
                    self.key_dim,
                    self.key_dim,
                    kernels[i],
                    1,
                    kernels[i] // 2,
                    groups=self.key_dim,
                )
            )
        self.qkvs = nn.ModuleList(qkvs)
        self.dws = nn.ModuleList(dws)
        self.proj = nn.Sequential(
            nn.ReLU(), Conv2dBN(self.d * num_heads, dim, bn_weight_init=0)
        )

        points = list(itertools.product(range(resolution), range(resolution)))
        n = len(points)
        attention_offsets = {}
        idxs = []
        for p1 in points:
            for p2 in points:
                offset = (abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))
                if offset not in attention_offsets:
                    attention_offsets[offset] = len(attention_offsets)
                idxs.append(attention_offsets[offset])
        self.attention_biases = nn.Parameter(
            torch.zeros(num_heads, len(attention_offsets))
        )
        self.register_buffer(
            "attention_bias_idxs", torch.LongTensor(idxs).view(n, n), persistent=False
        )

    def forward(self, x):
        b, c, h, w = x.shape  # (B, dim, R, R)
        n = h * w
        ab = self.attention_biases[:, self.attention_bias_idxs]  # (num_heads, N, N)

        feats_in = x.chunk(self.num_heads, dim=1)  # num_heads x (B, dim/nh, R, R)
        feats_out = []
        feat = feats_in[0]
        for i, qkv in enumerate(self.qkvs):
            if i > 0:
                feat = feat + feats_in[i]  # cascade
            feat = qkv(feat)  # (B, 2*kd + d, R, R)
            q, k, v = feat.view(b, -1, h, w).split(
                [self.key_dim, self.key_dim, self.d], dim=1
            )
            q = self.dws[i](q)  # token interaction, (B, kd, R, R)
            q, k, v = q.flatten(2), k.flatten(2), v.flatten(2)  # (B, *, N)
            attn = (q.transpose(-2, -1) @ k) * self.scale + ab[i]  # (B, N, N)
            attn = attn.softmax(dim=-1)
            feat = (v @ attn.transpose(-2, -1)).view(b, self.d, h, w)
            feats_out.append(feat)
        return self.proj(torch.cat(feats_out, 1))  # (B, dim, R, R)


class LocalWindowAttention(nn.Module):
    def __init__(self, dim, key_dim, num_heads=8, attn_ratio=4, resolution=14,
                 window_resolution=7, kernels=(5, 5, 5, 5)):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.resolution = resolution
        assert window_resolution > 0, "window_size must be greater than 0"
        self.window_resolution = window_resolution
        window_resolution = min(window_resolution, resolution)
        self.attn = CascadedGroupAttention(
            dim,
            key_dim,
            num_heads,
            attn_ratio=attn_ratio,
            resolution=window_resolution,
            kernels=kernels,
        )

    def forward(self, x):
        b, c, h, w = x.shape
        if h <= self.window_resolution and w <= self.window_resolution:
            return self.attn(x)

        ws = self.window_resolution
        x = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        pad_b = (ws - h % ws) % ws
        pad_r = (ws - w % ws) % ws
        if pad_b > 0 or pad_r > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        p_h, p_w = h + pad_b, w + pad_r
        n_h, n_w = p_h // ws, p_w // ws

        # window partition: (B, H, W, C) -> (B*nH*nW, C, ws, ws)
        x = (
            x.view(b, n_h, ws, n_w, ws, c)
            .transpose(2, 3)
            .reshape(b * n_h * n_w, ws, ws, c)
            .permute(0, 3, 1, 2)
        )
        x = self.attn(x)
        # window reverse
        x = (
            x.permute(0, 2, 3, 1)
            .view(b, n_h, n_w, ws, ws, c)
            .transpose(2, 3)
            .reshape(b, p_h, p_w, c)
        )
        if pad_b > 0 or pad_r > 0:
            x = x[:, :h, :w].contiguous()
        return x.permute(0, 3, 1, 2)  # (B, C, H, W)


class EfficientViTBlock(nn.Module):
    def __init__(self, ed, kd, nh=8, ar=4, resolution=14, window_resolution=7,
                 kernels=(5, 5, 5, 5)):
        super().__init__()
        self.dw0 = Residual(
            Conv2dBN(ed, ed, 3, 1, 1, groups=ed, bn_weight_init=0.0)
        )
        self.ffn0 = Residual(FFN(ed, int(ed * 2)))
        self.mixer = Residual(
            LocalWindowAttention(
                ed,
                kd,
                nh,
                attn_ratio=ar,
                resolution=resolution,
                window_resolution=window_resolution,
                kernels=kernels,
            )
        )
        self.dw1 = Residual(
            Conv2dBN(ed, ed, 3, 1, 1, groups=ed, bn_weight_init=0.0)
        )
        self.ffn1 = Residual(FFN(ed, int(ed * 2)))

    def forward(self, x):
        return self.ffn1(self.dw1(self.mixer(self.ffn0(self.dw0(x)))))


EFFICIENTVIT_CFG = {
    # name : (embed_dim, depth, num_heads, window_size, kernels)
    "m0": ([64, 128, 192], [1, 2, 3], [4, 4, 4], [7, 7, 7], [7, 5, 3, 3]),
    "m1": ([128, 144, 192], [1, 2, 3], [2, 3, 3], [7, 7, 7], [7, 5, 3, 3]),
    "m2": ([128, 192, 224], [1, 2, 3], [4, 3, 2], [7, 7, 7], [7, 5, 3, 3]),
    "m3": ([128, 240, 320], [1, 2, 3], [4, 3, 4], [7, 7, 7], [5, 5, 5, 5]),
    "m4": ([128, 256, 384], [1, 2, 3], [4, 4, 4], [7, 5, 3], [7, 5, 3, 3]),
    "m5": ([192, 288, 384], [1, 3, 4], [3, 3, 4], [7, 7, 7], [7, 5, 3, 3]),
}


class EfficientViTFeatures(nn.Module):
    """EfficientViT backbone (no ImageNet head).

    224 -> patch_embed (4 stride-2 convs, /16) -> 14 -> stage1
        -> PatchMerging -> 7 -> stage2 -> PatchMerging -> 4 -> stage3
    """

    def __init__(self, variant="m2", img_size=224, patch_size=16, in_chans=3,
                 key_dim=(16, 16, 16)):
        super().__init__()
        embed_dim, depth, num_heads, window_size, kernels = EFFICIENTVIT_CFG[variant]
        key_dim = list(key_dim)
        attn_ratio = [
            embed_dim[i] / (key_dim[i] * num_heads[i]) for i in range(len(embed_dim))
        ]
        self.num_features = embed_dim[-1]
        self.img_size = img_size

        self.patch_embed = nn.Sequential(
            Conv2dBN(in_chans, embed_dim[0] // 8, 3, 2, 1),
            nn.ReLU(),
            Conv2dBN(embed_dim[0] // 8, embed_dim[0] // 4, 3, 2, 1),
            nn.ReLU(),
            Conv2dBN(embed_dim[0] // 4, embed_dim[0] // 2, 3, 2, 1),
            nn.ReLU(),
            Conv2dBN(embed_dim[0] // 2, embed_dim[0], 3, 2, 1),
        )

        resolution = img_size // patch_size  # 14 for 224
        blocks = [[], [], []]
        for i in range(len(embed_dim)):
            for _ in range(depth[i]):
                blocks[i].append(
                    EfficientViTBlock(
                        embed_dim[i],
                        key_dim[i],
                        num_heads[i],
                        attn_ratio[i],
                        resolution,
                        window_size[i],
                        kernels,
                    )
                )
            if i < len(embed_dim) - 1:  # 'subsample' down-op between stages
                blocks[i + 1].append(
                    nn.Sequential(
                        Residual(
                            Conv2dBN(
                                embed_dim[i], embed_dim[i], 3, 1, 1, groups=embed_dim[i]
                            )
                        ),
                        Residual(FFN(embed_dim[i], int(embed_dim[i] * 2))),
                    )
                )
                blocks[i + 1].append(PatchMerging(embed_dim[i], embed_dim[i + 1]))
                resolution = (resolution - 1) // 2 + 1  # 14 -> 7 -> 4
                blocks[i + 1].append(
                    nn.Sequential(
                        Residual(
                            Conv2dBN(
                                embed_dim[i + 1],
                                embed_dim[i + 1],
                                3,
                                1,
                                1,
                                groups=embed_dim[i + 1],
                            )
                        ),
                        Residual(FFN(embed_dim[i + 1], int(embed_dim[i + 1] * 2))),
                    )
                )

        self.blocks1 = nn.Sequential(*blocks[0])
        self.blocks2 = nn.Sequential(*blocks[1])
        self.blocks3 = nn.Sequential(*blocks[2])

    def forward(self, x):
        x = self.patch_embed(x)  # (B, 128, 14, 14)
        x = self.blocks1(x)  # (B, 128, 14, 14)
        x = self.blocks2(x)  # (B, 192, 7, 7)
        x = self.blocks3(x)  # (B, 224, 4, 4)
        return x.mean([2, 3])  # (B, 224)


# ---------------------------------------------------------------------------
# ShuffViT-DFER
# ---------------------------------------------------------------------------


class ShuffViTClassifier(nn.Module):
    """Sec. II-C: three fully connected layers, two batch-norm, two ReLU, two dropout."""

    def __init__(self, in_features, num_classes, hidden=(512, 256), dropout=0.3):
        super().__init__()
        h1, h2 = hidden
        self.fc1 = nn.Linear(in_features, h1)
        self.bn1 = nn.BatchNorm1d(h1)
        self.act1 = nn.ReLU(inplace=True)
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(h1, h2)
        self.bn2 = nn.BatchNorm1d(h2)
        self.act2 = nn.ReLU(inplace=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(h2, num_classes)

    def forward(self, x):
        x = self.drop1(self.act1(self.bn1(self.fc1(x))))
        x = self.drop2(self.act2(self.bn2(self.fc2(x))))
        return self.fc3(x)


class ShuffViTDFER(nn.Module):
    def __init__(self, num_classes=7, pretrained=True, shufflenet_width="1.0x",
                 efficientvit_variant="m2", img_size=224, classifier_hidden=(512, 256),
                 dropout=0.3, efficientvit_checkpoint=None, use_timm_efficientvit=False,
                 freeze_backbones=False):
        super().__init__()
        self.img_size = img_size

        self.shufflenet = ShuffleNetV2Features(width=shufflenet_width)
        shuffle_dim = self.shufflenet.num_features

        self.timm_efficientvit = False
        if use_timm_efficientvit:
            try:
                import timm

                self.efficientvit = timm.create_model(
                    f"efficientvit_{efficientvit_variant}.r{img_size}_in1k",
                    pretrained=pretrained,
                    num_classes=0,
                )
                vit_dim = getattr(self.efficientvit, "num_features", None)
                if vit_dim is None:
                    vit_dim = EFFICIENTVIT_CFG[efficientvit_variant][0][-1]
                self.timm_efficientvit = True
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"timm EfficientViT unavailable ({exc}); using the local "
                    "implementation instead."
                )
                use_timm_efficientvit = False

        if not self.timm_efficientvit:
            self.efficientvit = EfficientViTFeatures(
                variant=efficientvit_variant, img_size=img_size
            )
            vit_dim = self.efficientvit.num_features

        self.shuffle_dim = shuffle_dim
        self.vit_dim = vit_dim
        self.fused_dim = shuffle_dim + vit_dim  # Z = X (+) Y

        self.classifier = ShuffViTClassifier(
            self.fused_dim, num_classes, hidden=classifier_hidden, dropout=dropout
        )

        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        if pretrained:
            self._load_pretrained(shufflenet_width, efficientvit_checkpoint)

        if freeze_backbones:
            for p in self.shufflenet.parameters():
                p.requires_grad = False
            for p in self.efficientvit.parameters():
                p.requires_grad = False

    def _load_pretrained(self, shufflenet_width, efficientvit_checkpoint):
        try:
            state = load_state_dict_from_url(
                SHUFFLENET_V2_URLS[shufflenet_width], progress=True
            )
            missing, unexpected = self.shufflenet.load_state_dict(state, strict=False)
            unexpected = [k for k in unexpected if not k.startswith("fc.")]
            if missing or unexpected:
                warnings.warn(
                    f"ShuffleNet V2: missing={missing[:5]} unexpected={unexpected[:5]}"
                )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Could not load ShuffleNet V2 ImageNet weights ({exc}).")

        if self.timm_efficientvit or efficientvit_checkpoint is None:
            return
        try:
            if str(efficientvit_checkpoint).startswith("http"):
                state = load_state_dict_from_url(efficientvit_checkpoint, progress=True)
            else:
                state = torch.load(efficientvit_checkpoint, map_location="cpu")
            state = state.get("model", state.get("state_dict", state))
            missing, unexpected = self.efficientvit.load_state_dict(state, strict=False)
            unexpected = [k for k in unexpected if not k.startswith("head.")]
            if missing or unexpected:
                warnings.warn(
                    f"EfficientViT: missing={missing[:5]} unexpected={unexpected[:5]}"
                )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Could not load EfficientViT weights ({exc}).")

    def forward_features(self, x):
        x_cnn = self.shufflenet(x)  # (B, 1024)
        x_vit = self.efficientvit(x)  # (B, 224)
        return torch.cat((x_cnn, x_vit), dim=1)  # (B, 1248)

    def forward(self, x):
        return self.classifier(self.forward_features(x))  # (B, num_classes)


def get_model(num_classes=7, **kwargs):
    """Build ShuffViT-DFER.

    kwargs: pretrained, shufflenet_width, efficientvit_variant, img_size,
            classifier_hidden, dropout, efficientvit_checkpoint,
            use_timm_efficientvit, freeze_backbones.
    """
    return ShuffViTDFER(num_classes=num_classes, **kwargs)

"""Latent-OFER: Detect, Mask, and Reconstruct with Latent Vectors for Occluded
Facial Expression Recognition (Lee, Lee & Yoo, arXiv:2307.11404).

Pipeline (Figure 2 of the paper):
    1. ViT-SVDD occlusion detector   -> per-patch occluded / unoccluded decision
    2. patch masking                 -> occluded patches are zeroed out
    3. hybrid reconstruction network -> ViT coarse fill + U-Net (self-assembly layer)
    4. expression-relevant ViT-latent vector extractor (CAM / spatial attention keys)
    5. FER head fusing CNN features (ResNet-18 + CBAM) with the selected latents
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ResNet18_Weights,
    VGG16_BN_Weights,
    ViT_B_16_Weights,
    resnet18,
    vgg16_bn,
    vit_b_16,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class ViTEncoder(nn.Module):
    """Patch encoder producing the ViT-latent vectors used everywhere downstream.

    The paper uses an ImageNet pretrained ViT with 16x16 patches on 224x224 inputs,
    i.e. 196 patches (Section 3.2 / Section 1).
    """

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        pretrained=True,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size**2
        self.pretrained = pretrained

        if pretrained:
            self.backbone = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
            self.embed_dim = 768
        else:
            self.embed_dim = embed_dim
            self.patch_embed = nn.Conv2d(
                3, embed_dim, kernel_size=patch_size, stride=patch_size
            )
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.num_patches, embed_dim)
            )
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            self.blocks = nn.ModuleList(
                [
                    TransformerBlock(embed_dim, num_heads, mlp_ratio)
                    for _ in range(depth)
                ]
            )
            self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, x):
        # (B, 3, 224, 224) -> (B, 196, D)
        if self.pretrained:
            vit = self.backbone
            tokens = vit._process_input(x)  # (B, 196, 768)
            cls = vit.class_token.expand(tokens.shape[0], -1, -1)  # (B, 1, 768)
            tokens = torch.cat([cls, tokens], dim=1)  # (B, 197, 768)
            tokens = vit.encoder(tokens)
            return tokens[:, 1:]  # drop the class token

        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, 196, D)
        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class ViTSVDD(nn.Module):
    """Patch-level one-class detector (Section 3.1, Eq. 1).

    A small projection head maps every ViT-latent vector into the SVDD feature
    space F; unoccluded patches are pulled towards the hypersphere centre c.
    A patch whose squared distance to c exceeds the radius is declared occluded.
    The centre and the radius are non-learnable statistics updated online
    (the radius is the (1 - nu) quantile of the distances of the current batch).
    """

    def __init__(self, embed_dim=768, hidden_dim=256, svdd_dim=128, nu=0.1, momentum=0.05):
        super().__init__()
        self.nu = nu
        self.momentum = momentum
        self.head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim, svdd_dim, bias=False),
        )
        self.register_buffer("center", torch.zeros(svdd_dim))
        self.register_buffer("radius", torch.tensor(0.0))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def _update_statistics(self, z, dist):
        # z: (B, N, S), dist: (B, N)
        batch_center = z.reshape(-1, z.shape[-1]).mean(0)
        batch_radius = torch.quantile(dist.detach().flatten().float(), 1.0 - self.nu)
        if self.initialized.item() == 0:
            self.center.copy_(batch_center)
            self.radius.copy_(batch_radius)
            self.initialized.fill_(1)
        else:
            self.center.mul_(1 - self.momentum).add_(self.momentum * batch_center)
            self.radius.mul_(1 - self.momentum).add_(self.momentum * batch_radius)

    def forward(self, latents, max_occlusion_ratio=0.5):
        # latents: (B, N, D). Detached so that the one-class objective cannot
        # collapse the shared ViT representation.
        z = self.head(latents.detach())  # (B, N, S)
        dist = ((z - self.center) ** 2).sum(-1)  # (B, N)

        if self.training:
            self._update_statistics(z, dist)

        b, n = dist.shape
        k = max(1, int(n * max_occlusion_ratio))
        topk_idx = dist.topk(k, dim=1).indices  # (B, k)
        budget = torch.zeros_like(dist, dtype=torch.bool).scatter_(1, topk_idx, True)
        occ_mask = (dist > self.radius) & budget  # (B, N) bool

        svdd_loss = dist.mean()
        return occ_mask, dist, svdd_loss


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.op = nn.Sequential(nn.MaxPool2d(2), ConvBlock(in_ch, out_ch))

    def forward(self, x):
        return self.op(x)


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        return self.conv(torch.cat([x, skip], dim=1))


class SelfAssemblyLayer(nn.Module):
    """Self-assembly layer (Section 3.2.2, Eq. 2-3).

    Every hole location is regenerated as a similarity-weighted combination of
    three candidates:
      * p_s   : the patch at the mirrored position of the horizontally flipped
                feature map, averaged with its peripheral patches (face symmetry)
      * p_k   : the most similar patch inside the unmasked region
      * p_i-1 : the previously generated patch (raster order)
    Weights are normalised cross-correlations S(p, p_x) = <p, p_x> / (|p| |p_x|).
    """

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, feat, mask):
        # feat: (B, C, H, W), mask: (B, 1, H, W) with 1 on the occluded region
        b, c, h, w = feat.shape
        n = h * w

        f = feat.flatten(2).transpose(1, 2)  # (B, N, C)
        fn = F.normalize(f, dim=-1, eps=self.eps)
        known = (1.0 - mask).flatten(1)  # (B, N), 1 where the patch is valid

        # --- p_k: most similar patch among the unmasked region -----------------
        sim = torch.bmm(fn, fn.transpose(1, 2))  # (B, N, N)
        sim = sim.masked_fill(known.unsqueeze(1) < 0.5, -1e4)
        eye = torch.eye(n, device=feat.device, dtype=torch.bool).unsqueeze(0)
        sim = sim.masked_fill(eye, -1e4)
        s_known, idx_k = sim.max(dim=-1)  # (B, N), (B, N)
        p_k = torch.gather(f, 1, idx_k.unsqueeze(-1).expand(-1, -1, c))  # (B, N, C)

        # --- p_s: mirrored patch averaged with its peripheral patches ----------
        flipped = torch.flip(feat, dims=[-1])
        p_s = F.avg_pool2d(flipped, kernel_size=3, stride=1, padding=1)
        p_s = p_s.flatten(2).transpose(1, 2)  # (B, N, C)
        s_sym = (fn * F.normalize(p_s, dim=-1, eps=self.eps)).sum(-1)  # (B, N)

        # --- p_(i-1): previously generated patch in raster order ---------------
        p_prev = torch.cat([torch.zeros_like(f[:, :1]), f[:, :-1]], dim=1)
        s_prev = (fn * F.normalize(p_prev, dim=-1, eps=self.eps)).sum(-1)  # (B, N)

        s_sym = s_sym.clamp(min=0.0) * (1.0 - known)
        s_known = s_known.clamp(min=0.0)
        s_prev = s_prev.clamp(min=0.0)
        # S_0 = 0, the first patch has no previously generated predecessor
        s_prev = torch.cat([torch.zeros_like(s_prev[:, :1]), s_prev[:, 1:]], dim=1)

        denom = s_sym + s_known + s_prev + self.eps
        p_new = (
            (s_sym / denom).unsqueeze(-1) * p_s
            + (s_known / denom).unsqueeze(-1) * p_k
            + (s_prev / denom).unsqueeze(-1) * p_prev
        )  # (B, N, C)

        known3 = known.unsqueeze(-1)
        out = f * known3 + p_new * (1.0 - known3)
        out = out.transpose(1, 2).reshape(b, c, h, w)
        return self.fuse(out)


class HybridReconstructionNetwork(nn.Module):
    """Hybrid reconstruction network (Section 3.2).

    A ViT branch coarsely fills the masked patches, a U-Net CNN branch refines
    them; the ViT-latent vectors are injected at the bottleneck and the
    self-assembly layer sits inside the encoder at the ViT patch resolution.
    """

    def __init__(self, embed_dim=768, patch_size=16, grid_size=14, base_ch=64):
        super().__init__()
        self.patch_size = patch_size
        self.grid_size = grid_size

        self.vit_pixel_head = nn.Linear(embed_dim, patch_size * patch_size * 3)

        c1, c2, c3, c4, c5 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 8
        self.enc1 = ConvBlock(4, c1)  # (B, 64, 224, 224)
        self.enc2 = Down(c1, c2)  # (B, 128, 112, 112)
        self.enc3 = Down(c2, c3)  # (B, 256, 56, 56)
        self.enc4 = Down(c3, c4)  # (B, 512, 28, 28)
        self.enc5 = Down(c4, c5)  # (B, 512, 14, 14)

        self.self_assembly = SelfAssemblyLayer(c5)
        self.latent_proj = nn.Conv2d(embed_dim, c5, kernel_size=1)
        self.bottleneck = ConvBlock(c5 * 2, c5)  # (B, 512, 14, 14)

        self.dec4 = Up(c5, c4, c3)  # (B, 256, 28, 28)
        self.dec3 = Up(c3, c3, c2)  # (B, 128, 56, 56)
        self.dec2 = Up(c2, c2, c1)  # (B, 64, 112, 112)
        self.dec1 = Up(c1, c1, c1)  # (B, 64, 224, 224)
        self.out_conv = nn.Conv2d(c1, 3, kernel_size=3, padding=1)

    def unpatchify(self, tokens):
        # (B, N, D) -> (B, 3, H, W)
        b = tokens.shape[0]
        g, p = self.grid_size, self.patch_size
        x = self.vit_pixel_head(tokens)  # (B, N, p*p*3)
        x = x.view(b, g, g, p, p, 3)
        x = x.permute(0, 5, 1, 3, 2, 4)  # (B, 3, g, p, g, p)
        return x.reshape(b, 3, g * p, g * p)

    def encode(self, image, mask):
        x = torch.cat([image, mask], dim=1)  # (B, 4, 224, 224)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        return e1, e2, e3, e4, e5

    def forward(self, image, mask, latents):
        # image: (B, 3, 224, 224) already zeroed on the occluded patches
        # mask:  (B, 1, 224, 224) with 1 on the occluded pixels
        # latents: (B, 196, D)
        vit_coarse = torch.sigmoid(self.unpatchify(latents))  # (B, 3, 224, 224)
        vit_filled = image * (1.0 - mask) + vit_coarse * mask

        e1, e2, e3, e4, e5 = self.encode(vit_filled, mask)

        mask_patch = F.adaptive_max_pool2d(mask, output_size=e5.shape[-2:])
        assembled = self.self_assembly(e5, mask_patch)  # (B, 512, 14, 14)

        b, n, d = latents.shape
        latent_map = latents.transpose(1, 2).reshape(b, d, self.grid_size, self.grid_size)
        latent_map = self.latent_proj(latent_map)  # (B, 512, 14, 14)
        bottleneck = self.bottleneck(torch.cat([assembled, latent_map], dim=1))

        d4 = self.dec4(bottleneck, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        reconstruction = torch.sigmoid(self.out_conv(d1))  # (B, 3, 224, 224)

        return reconstruction, vit_coarse, assembled, bottleneck


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        avg = self.mlp(x.mean(dim=(2, 3)))
        mx = self.mlp(x.amax(dim=(2, 3)))
        return torch.sigmoid(avg + mx).view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))  # (B, 1, H, W)


class ExpressionRelevantExtractor(nn.Module):
    """Expression-relevant ViT-latent vector extractor (Section 3.3, Figure 4).

    The spatial-attention / CAM map of the CNN branch is used as a key: only the
    latent vectors whose spatial weight is in the top 50% are read from the ViT
    latent space. Latent vectors of patches flagged as occluded are never read.
    """

    def __init__(self, embed_dim=768, out_dim=512, topk_ratio=0.5):
        super().__init__()
        self.topk_ratio = topk_ratio
        self.proj = nn.Sequential(
            nn.LayerNorm(embed_dim, eps=1e-6),
            nn.Linear(embed_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, latents, attention_map, occ_mask):
        # latents: (B, N, D), attention_map: (B, 1, h, w), occ_mask: (B, N) bool
        b, n, d = latents.shape
        grid = int(n**0.5)
        attn = F.interpolate(
            attention_map, size=(grid, grid), mode="bilinear", align_corners=False
        )
        scores = attn.flatten(1)  # (B, N)

        masked_scores = scores.masked_fill(occ_mask, -1e4)
        all_occluded = occ_mask.all(dim=1, keepdim=True)
        scores = torch.where(all_occluded, scores, masked_scores)

        k = max(1, int(n * self.topk_ratio))
        values, idx = scores.topk(k, dim=1)  # (B, k)
        selected = torch.gather(latents, 1, idx.unsqueeze(-1).expand(-1, -1, d))

        weights = values.clamp(min=0.0)
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-6)
        pooled = (selected * weights.unsqueeze(-1)).sum(dim=1)  # (B, D)
        return self.proj(pooled), idx  # (B, out_dim)


class FERNetwork(nn.Module):
    """Attention based FER network (Section 3.3).

    ResNet-18 backbone + channel/spatial attention (CBAM); the CNN feature is
    concatenated with the expression-relevant ViT-latent vectors.
    """

    def __init__(self, num_classes=7, embed_dim=768, pretrained=True, dropout=0.3):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        self.backbone = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.channel_attention = ChannelAttention(512)
        self.spatial_attention = SpatialAttention()
        self.latent_extractor = ExpressionRelevantExtractor(embed_dim, 512)

        self.aux_head = nn.Linear(512, num_classes)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(1024, num_classes)
        )

    def refine(self, x):
        # x: (B, 3, 224, 224) -> feature (B, 512), attention map (B, 1, 7, 7)
        feat = self.backbone(x)  # (B, 512, 7, 7)
        feat = feat * self.channel_attention(feat)
        attn = self.spatial_attention(feat)  # (B, 1, 7, 7)
        feat = feat * attn
        return feat.mean(dim=(2, 3)), attn

    def expression_logits(self, x):
        cnn_feat, _ = self.refine(x)
        return self.aux_head(cnn_feat)

    def forward(self, x, latents, occ_mask):
        cnn_feat, attn = self.refine(x)  # (B, 512), (B, 1, 7, 7)
        latent_feat, _ = self.latent_extractor(latents, attn, occ_mask)  # (B, 512)
        fused = torch.cat([cnn_feat, latent_feat], dim=1)  # (B, 1024)
        return self.head(fused), self.aux_head(cnn_feat), attn


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN discriminator L_d [36]."""

    def __init__(self, in_ch=3, base_ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_ch * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_ch * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 4, base_ch * 8, 4, 1, 1, bias=False),
            nn.BatchNorm2d(base_ch * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 8, 1, 4, 1, 1),
        )

    def forward(self, x):
        return self.net(x)


class FeaturePatchDiscriminator(nn.Module):
    """Feature patch discriminator L_df [19]: PatchGAN on frozen VGG features."""

    def __init__(self, pretrained=True, base_ch=64):
        super().__init__()
        weights = VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None
        self.feature_extractor = vgg16_bn(weights=weights).features[:23]  # relu3_3
        for param in self.feature_extractor.parameters():
            param.requires_grad_(False)
        self.net = nn.Sequential(
            nn.Conv2d(256, base_ch * 4, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 4, base_ch * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_ch * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 8, base_ch * 8, 4, 1, 1, bias=False),
            nn.BatchNorm2d(base_ch * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 8, 1, 4, 1, 1),
        )
        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )

    def train(self, mode=True):
        super().train(mode)
        self.feature_extractor.eval()
        return self

    def forward(self, x):
        feat = self.feature_extractor((x - self.mean) / self.std)  # (B, 256, 56, 56)
        return self.net(feat)


class LatentOFER(nn.Module):
    def __init__(
        self,
        num_classes=7,
        img_size=224,
        patch_size=16,
        embed_dim=768,
        vit_depth=12,
        vit_num_heads=12,
        pretrained=True,
        nu=0.1,
        max_occlusion_ratio=0.5,
        latent_topk_ratio=0.5,
        use_adversarial=True,
        lambda_cls=1.0,
        lambda_aux=0.1,
        lambda_re=1.0,
        lambda_c=0.01,
        lambda_sc=1.0,
        lambda_d=0.002,
        lambda_svdd=0.1,
    ):
        super().__init__()
        self.grid_size = img_size // patch_size
        self.patch_size = patch_size
        self.max_occlusion_ratio = max_occlusion_ratio
        self.use_adversarial = use_adversarial

        self.lambda_cls = lambda_cls
        self.lambda_aux = lambda_aux
        self.lambda_re = lambda_re
        self.lambda_c = lambda_c
        self.lambda_sc = lambda_sc
        self.lambda_d = lambda_d
        self.lambda_svdd = lambda_svdd

        self.vit = ViTEncoder(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=vit_depth,
            num_heads=vit_num_heads,
            pretrained=pretrained,
        )
        dim = self.vit.embed_dim

        self.occlusion_detector = ViTSVDD(embed_dim=dim, nu=nu)
        self.reconstruction = HybridReconstructionNetwork(
            embed_dim=dim, patch_size=patch_size, grid_size=self.grid_size
        )
        self.fer = FERNetwork(
            num_classes=num_classes, embed_dim=dim, pretrained=pretrained
        )
        self.fer.latent_extractor.topk_ratio = latent_topk_ratio

        if use_adversarial:
            self.patch_discriminator = PatchDiscriminator()
            self.feature_discriminator = FeaturePatchDiscriminator(pretrained=pretrained)

        self.register_buffer(
            "img_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "img_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )

    def normalize(self, x):
        return (x - self.img_mean) / self.img_std

    def patch_mask_to_image(self, occ_mask):
        # (B, N) bool -> (B, 1, 224, 224) float
        b, n = occ_mask.shape
        m = occ_mask.float().view(b, 1, self.grid_size, self.grid_size)
        return F.interpolate(m, scale_factor=self.patch_size, mode="nearest")

    def generator_parameters(self):
        skip = ("patch_discriminator", "feature_discriminator")
        return [
            p
            for name, p in self.named_parameters()
            if not name.startswith(skip) and p.requires_grad
        ]

    def discriminator_parameters(self):
        if not self.use_adversarial:
            return []
        return [
            p
            for p in list(self.patch_discriminator.parameters())
            + list(self.feature_discriminator.net.parameters())
            if p.requires_grad
        ]

    def discriminator_loss(self, real, fake):
        # LSGAN objective for the two discriminators, real/fake in [0, 1]
        if not self.use_adversarial:
            return torch.zeros((), device=real.device)
        fake = fake.detach()
        loss = 0.0
        for disc in (self.patch_discriminator, self.feature_discriminator):
            pred_real = disc(real)
            pred_fake = disc(fake)
            loss = loss + 0.5 * (
                F.mse_loss(pred_real, torch.ones_like(pred_real))
                + F.mse_loss(pred_fake, torch.zeros_like(pred_fake))
            )
        return loss

    def _adversarial_generator_loss(self, fake):
        loss = 0.0
        for disc in (self.patch_discriminator, self.feature_discriminator):
            pred = disc(fake)
            loss = loss + F.mse_loss(pred, torch.ones_like(pred))
        return loss

    def _reconstruction_loss(self, prediction, target, mask):
        # accumulated in fp32: the sums run over ~1e5 elements and would
        # overflow under autocast
        diff = torch.abs(prediction.float() - target.float())
        mask = mask.float()
        valid = 1.0 - mask
        hole = (diff * mask).sum() / (mask.sum() + 1e-6)
        outside = (diff * valid).sum() / (valid.sum() + 1e-6)
        return 6.0 * hole + outside

    def forward(self, x, labels=None, gt=None, return_aux=False):
        # x: (B, 3, 224, 224) in [0, 1]
        if gt is None:
            gt = x

        # --- 1. detection ------------------------------------------------------
        latents_det = self.vit(self.normalize(x))  # (B, 196, D)
        occ_mask, dist, svdd_loss = self.occlusion_detector(
            latents_det, self.max_occlusion_ratio
        )

        # --- 2. masking --------------------------------------------------------
        mask = self.patch_mask_to_image(occ_mask)  # (B, 1, 224, 224)
        x_masked = x * (1.0 - mask)

        # --- 3. hybrid reconstruction -----------------------------------------
        latents_rec = self.vit(self.normalize(x_masked))  # (B, 196, D)
        reconstruction, vit_coarse, assembled, bottleneck = self.reconstruction(
            x_masked, mask, latents_rec
        )
        deoccluded = x * (1.0 - mask) + reconstruction * mask

        # --- 4 & 5. expression-relevant latents + FER --------------------------
        logits, aux_logits, attn = self.fer(
            self.normalize(deoccluded), latents_rec, occ_mask
        )
        predictions = torch.argmax(logits, dim=1)

        aux = {
            "occlusion_mask": occ_mask,
            "mask_image": mask,
            "masked_image": x_masked,
            "vit_coarse": vit_coarse,
            "reconstruction": reconstruction,
            "deoccluded": deoccluded,
            "attention_map": attn,
            "svdd_distance": dist,
        }

        if labels is None:
            return (predictions, logits, aux) if return_aux else (predictions, logits)

        # --- losses ------------------------------------------------------------
        cls_loss = F.cross_entropy(logits, labels, label_smoothing=0.1)
        aux_cls_loss = F.cross_entropy(aux_logits, labels, label_smoothing=0.1)

        re_loss = self._reconstruction_loss(
            reconstruction, gt, mask
        ) + self._reconstruction_loss(vit_coarse, gt, mask)

        # consistency loss L_c [28]: the self-assembly feature and the bottleneck
        # feature must match the encoder feature of the ground-truth image.
        with torch.no_grad():
            gt_feat = self.reconstruction.encode(gt, torch.zeros_like(mask))[4]
        mask_patch = F.adaptive_max_pool2d(mask, output_size=gt_feat.shape[-2:])
        hole = mask_patch.sum() * gt_feat.shape[1] + 1e-6
        c_loss = (
            ((assembled - gt_feat) ** 2 * mask_patch).sum()
            + ((bottleneck - gt_feat) ** 2 * mask_patch).sum()
        ) / hole

        # semantic consistency loss L_sc (Eq. 4)
        with torch.no_grad():
            gt_probs = F.softmax(
                self.fer.expression_logits(self.normalize(gt)), dim=1
            )
        rec_logits = self.fer.expression_logits(self.normalize(reconstruction))
        sc_loss = -(gt_probs * F.log_softmax(rec_logits, dim=1)).sum(dim=1).mean()

        if self.use_adversarial:
            adv_loss = self._adversarial_generator_loss(deoccluded)
        else:
            adv_loss = torch.zeros((), device=x.device)

        loss = (
            self.lambda_cls * cls_loss
            + self.lambda_aux * aux_cls_loss
            + self.lambda_re * re_loss
            + self.lambda_c * c_loss
            + self.lambda_sc * sc_loss
            + self.lambda_d * adv_loss
            + self.lambda_svdd * svdd_loss
        )

        if return_aux:
            aux["losses"] = {
                "cls": cls_loss.detach(),
                "aux_cls": aux_cls_loss.detach(),
                "reconstruction": re_loss.detach(),
                "consistency": c_loss.detach(),
                "semantic_consistency": sc_loss.detach(),
                "adversarial": adv_loss.detach(),
                "svdd": svdd_loss.detach(),
            }
            return predictions, logits, loss, aux
        return predictions, logits, loss


def get_model(num_classes=7, **kwargs):
    return LatentOFER(num_classes=num_classes, **kwargs)

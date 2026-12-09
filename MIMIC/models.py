"""MIMIC: Mask Image Pre-training with MIx Contrastive fine-tuning for FER.

Reference: F. Zhang, X. Guo, X. Peng, A. Kot,
"MIMIC: Mask Image Pre-training with Mix Contrastive Fine-tuning for Facial
Expression Recognition", arXiv:2401.07245v1.

Stage 1 (Section III-A): a vanilla ViT encoder is pre-trained on a mid-scale
general image dataset with masked image reconstruction (Eq. 2), following the
MAE recipe [16].
Stage 2 (Section III-B): the decoder is dropped, the encoder is fine-tuned on
FER data with a classification head and an extra mix-supervised contrastive
branch (Eq. 11-14).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import StochasticDepth

# ---------------------------------------------------------------------------
# Fixed 2D sin-cos positional embeddings (MAE)
# ---------------------------------------------------------------------------


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    # pos: (M,) -> (M, embed_dim)
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=torch.float32)
    omega = omega / (embed_dim / 2.0)
    omega = 1.0 / (10000.0**omega)  # (embed_dim/2,)

    out = pos.reshape(-1).float()[:, None] * omega[None, :]  # (M, embed_dim/2)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)  # (M, embed_dim)


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=True):
    # -> (grid_size**2 [+1], embed_dim), row-major order (h * grid_size + w)
    assert embed_dim % 4 == 0
    idx = torch.arange(grid_size, dtype=torch.float32)
    grid_h = idx.reshape(-1, 1).repeat(1, grid_size).reshape(-1)  # (grid_size**2,)
    grid_w = idx.reshape(1, -1).repeat(grid_size, 1).reshape(-1)  # (grid_size**2,)

    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid_h)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid_w)
    pos_embed = torch.cat([emb_h, emb_w], dim=1)  # (grid_size**2, embed_dim)

    if cls_token:
        pos_embed = torch.cat([torch.zeros(1, embed_dim), pos_embed], dim=0)
    return pos_embed


# ---------------------------------------------------------------------------
# Vanilla ViT building blocks
# ---------------------------------------------------------------------------


class Mlp(nn.Module):
    def __init__(self, dim, hidden_dim, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, heads, N, N)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)  # (B, N, C)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads, qkv_bias, attn_drop, drop)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop)
        self.drop_path = StochasticDepth(drop_path, "row")

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size**2
        self.proj = nn.Conv2d(in_chans, embed_dim, patch_size, stride=patch_size)

    def forward(self, x):
        # (B, C, H, W) -> (B, num_patches, embed_dim)
        x = self.proj(x)  # (B, D, grid, grid)
        return x.flatten(2).transpose(1, 2)


# ---------------------------------------------------------------------------
# ViT encoder (supports MAE-style random masking)
# ---------------------------------------------------------------------------


class VisionTransformer(nn.Module):
    """Vanilla ViT-B/16 style encoder, the only backbone used by MIMIC."""

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False
        )

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [
                Block(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias=True,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = get_2d_sincos_pos_embed(
            self.embed_dim, self.patch_embed.grid_size, cls_token=True
        )
        self.pos_embed.data.copy_(pos_embed.unsqueeze(0))

        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.patch_embed.proj.bias)
        nn.init.normal_(self.cls_token, std=0.02)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def random_masking(x, mask_ratio):
        """Per-sample random masking by shuffling (MAE).

        x: (B, L, D) -> kept tokens (B, len_keep, D), mask (B, L), ids_restore (B, L)
        """
        B, L, D = x.shape
        len_keep = max(1, int(L * (1.0 - mask_ratio)))

        noise = torch.rand(B, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)  # small -> keep
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]  # (B, len_keep)
        x_masked = torch.gather(
            x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D)
        )  # (B, len_keep, D)

        mask = torch.ones(B, L, device=x.device)  # 1 = removed
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_masked, mask, ids_restore

    def forward_tokens(self, x, mask_ratio=0.0, apply_norm=True):
        # x: (B, C, H, W) -> tokens (B, 1 + L_kept, D)
        x = self.patch_embed(x)  # (B, L, D)
        x = x + self.pos_embed[:, 1:, :]

        mask, ids_restore = None, None
        if mask_ratio > 0.0:
            x, mask, ids_restore = self.random_masking(x, mask_ratio)

        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)  # (B, 1, D)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, 1 + L_kept, D)

        for blk in self.blocks:
            x = blk(x)
        if apply_norm:
            x = self.norm(x)
        return x, mask, ids_restore

    def forward(self, x):
        tokens, _, _ = self.forward_tokens(x, mask_ratio=0.0, apply_norm=True)
        return tokens


# ---------------------------------------------------------------------------
# Stage 1: mask image pre-training (Eq. 2, Algorithm 1 lines 1-6)
# ---------------------------------------------------------------------------


class MIMICPretrainModel(nn.Module):
    """Masked image reconstruction pre-training (MAE recipe, Sec. III-A).

    The paper states "the mask strategy and training epochs are set based on the
    analysis in [16]" (MAE): 75% random masking, an asymmetric 8-block / 512-dim
    decoder, and normalized-pixel reconstruction targets computed on the masked
    patches only.
    """

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        decoder_embed_dim=512,
        decoder_depth=8,
        decoder_num_heads=16,
        mlp_ratio=4.0,
        mask_ratio=0.75,
        norm_pix_loss=True,
    ):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss
        self.patch_size = patch_size
        self.in_chans = in_chans

        self.encoder = VisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
        )
        num_patches = self.encoder.patch_embed.num_patches
        grid_size = self.encoder.patch_embed.grid_size

        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False
        )
        self.decoder_blocks = nn.ModuleList(
            [
                Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True)
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim, eps=1e-6)
        self.decoder_pred = nn.Linear(
            decoder_embed_dim, patch_size * patch_size * in_chans, bias=True
        )

        decoder_pos_embed = get_2d_sincos_pos_embed(
            decoder_embed_dim, grid_size, cls_token=True
        )
        self.decoder_pos_embed.data.copy_(decoder_pos_embed.unsqueeze(0))
        nn.init.normal_(self.mask_token, std=0.02)
        for m in self.decoder_blocks.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in [self.decoder_embed, self.decoder_pred]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def patchify(self, imgs):
        # (B, C, H, W) -> (B, L, patch_size**2 * C)
        p, c = self.patch_size, self.in_chans
        B, C, H, W = imgs.shape
        h, w = H // p, W // p
        x = imgs.reshape(B, c, h, p, w, p)
        x = torch.einsum("bchpwq->bhwpqc", x)
        return x.reshape(B, h * w, p * p * c)

    def unpatchify(self, x):
        # (B, L, patch_size**2 * C) -> (B, C, H, W)
        p, c = self.patch_size, self.in_chans
        B, L, _ = x.shape
        h = w = int(math.sqrt(L))
        x = x.reshape(B, h, w, p, p, c)
        x = torch.einsum("bhwpqc->bchpwq", x)
        return x.reshape(B, c, h * p, w * p)

    def forward_decoder(self, latent, ids_restore):
        # latent: (B, 1 + len_keep, D_enc) -> pred (B, L, p*p*C)
        x = self.decoder_embed(latent)  # (B, 1 + len_keep, D_dec)
        B, _, D = x.shape
        L = ids_restore.shape[1]

        mask_tokens = self.mask_token.expand(B, L + 1 - x.shape[1], -1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # (B, L, D_dec)
        x_ = torch.gather(
            x_, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, D)
        )  # unshuffle
        x = torch.cat([x[:, :1, :], x_], dim=1)  # (B, L + 1, D_dec)

        x = x + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)  # (B, L + 1, p*p*C)
        return x[:, 1:, :]

    def reconstruction_loss(self, imgs, pred, mask):
        # Eq. 2, restricted to the masked patches
        target = self.patchify(imgs)  # (B, L, p*p*C)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.0e-6) ** 0.5

        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # (B, L)
        return (loss * mask).sum() / mask.sum().clamp(min=1.0)

    def forward(self, imgs, mask_ratio=None):
        mask_ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        latent, mask, ids_restore = self.encoder.forward_tokens(
            imgs, mask_ratio=mask_ratio, apply_norm=True
        )
        pred = self.forward_decoder(latent, ids_restore)  # (B, L, p*p*C)
        loss = self.reconstruction_loss(imgs, pred, mask)
        return loss, pred, mask

    @torch.no_grad()
    def reconstruct(self, imgs, mask_ratio=None):
        """Returns (masked_input, reconstruction, full_reconstruction) as images."""
        mask_ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        latent, mask, ids_restore = self.encoder.forward_tokens(
            imgs, mask_ratio=mask_ratio, apply_norm=True
        )
        pred = self.forward_decoder(latent, ids_restore)  # (B, L, p*p*C)

        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            pred = pred * (var + 1.0e-6) ** 0.5 + mean

        m = mask.unsqueeze(-1)  # (B, L, 1), 1 = masked
        pasted = target * (1 - m) + pred * m
        visible = target * (1 - m)
        return (
            self.unpatchify(visible),
            self.unpatchify(pasted),
            self.unpatchify(pred),
        )


# ---------------------------------------------------------------------------
# Mixing strategy (Eq. 9-10, Fig. 4): Mixup + CutMix
# ---------------------------------------------------------------------------


def rand_bbox(height, width, lam, device=None):
    cut_ratio = math.sqrt(1.0 - lam)
    cut_h, cut_w = int(height * cut_ratio), int(width * cut_ratio)
    cy = int(torch.randint(height, (1,), device=device).item())
    cx = int(torch.randint(width, (1,), device=device).item())

    y1, y2 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, height)
    x1, x2 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, width)
    return y1, y2, x1, x2


def mix_batch(x, y_onehot, alpha=2.0, cutmix_prob=0.5):
    """Mix(x_a, x_b) = lam * x_a + (1 - lam) * x_b with lam ~ Beta(alpha, alpha).

    The paper implements the mixing "by a combination of Mixup and CutMix", so a
    coin flip selects which of the two operators realises the sampled ratio.
    Returns mixed images (B, C, H, W), mixed soft labels (B, num_classes),
    the permutation used and the effective lam.
    """
    B = x.size(0)
    beta = torch.distributions.Beta(
        torch.tensor(float(alpha)), torch.tensor(float(alpha))
    )
    lam = float(beta.sample().item())  # Eq. 9
    index = torch.randperm(B, device=x.device)

    if torch.rand(1).item() < cutmix_prob:
        y1, y2, x1, x2 = rand_bbox(x.size(2), x.size(3), lam, device=x.device)
        x_mix = x.clone()
        x_mix[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
        lam = 1.0 - ((y2 - y1) * (x2 - x1) / float(x.size(2) * x.size(3)))
    else:
        x_mix = lam * x + (1.0 - lam) * x[index]

    y_mix = lam * y_onehot + (1.0 - lam) * y_onehot[index]
    return x_mix, y_mix, index, lam


# ---------------------------------------------------------------------------
# Mix-supervised contrastive loss (Eq. 11-13)
# ---------------------------------------------------------------------------


class MixSupConLoss(nn.Module):
    """Mix-supervised contrastive loss.

    A mixed sample j is a positive of anchor i when the distance between the
    anchor one-hot label and the mixed soft label stays below the threshold t
    (Eq. 13). For probability vectors, the total-variation distance
    0.5 * ||y_i - Mix(y_a, y_b)||_1 reduces to 1 - Mix(y_a, y_b)[y_i], so the
    rule is "the mixed label keeps at least (1 - t) of the anchor class".
    """

    def __init__(self, temperature=0.07, threshold=0.5):
        super().__init__()
        self.temperature = temperature
        self.threshold = threshold

    def forward(self, z, y_soft, y_hard=None):
        # z: (N, P) L2-normalised projections, y_soft: (N, C)
        N = z.size(0)
        if y_hard is None:
            y_hard = y_soft.argmax(dim=1)

        # dist[i, j] = 1 - y_soft[j, y_hard[i]]
        dist = 1.0 - y_soft[:, y_hard].t()  # (N, N)
        self_mask = 1.0 - torch.eye(N, device=z.device)
        pos_mask = (dist <= self.threshold).float() * self_mask  # (N, N)

        sim = z @ z.t() / self.temperature  # (N, N)
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()

        exp_sim = torch.exp(sim) * self_mask
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)

        pos_count = pos_mask.sum(dim=1)  # (N,)
        valid = pos_count > 0
        if valid.sum() == 0:
            return z.sum() * 0.0

        mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / pos_count.clamp(min=1.0)
        return -mean_log_prob_pos[valid].mean()


# ---------------------------------------------------------------------------
# Stage 2: contrastive fine-tuning model (Sec. III-B, Algorithm 1 lines 7-14)
# ---------------------------------------------------------------------------


class MIMICForFER(nn.Module):
    """ViT encoder + classification head + mix-supervised contrastive branch.

    Ablations of the paper fix two design choices: global average pooling over
    the patch tokens instead of the class token (Table IV), and a *dense*
    projection head (linear-ReLU-linear) instead of a linear one (Table III).
    """

    def __init__(
        self,
        num_classes=7,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        drop_path_rate=0.1,
        global_pool=True,
        projection="dense",
        proj_dim=128,
        temperature=0.07,
        mscl_weight=0.1,
        mix_threshold=0.5,
        mix_alpha=2.0,
        cutmix_prob=0.5,
        label_smoothing=0.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.global_pool = global_pool
        self.mscl_weight = mscl_weight
        self.mix_alpha = mix_alpha
        self.cutmix_prob = cutmix_prob
        self.label_smoothing = label_smoothing

        self.encoder = VisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_path_rate=drop_path_rate,
        )

        # With GAP the encoder's final norm is replaced by a norm after pooling.
        self.fc_norm = nn.LayerNorm(embed_dim, eps=1e-6) if global_pool else nn.Identity()
        self.head = nn.Linear(embed_dim, num_classes)

        if projection == "dense":
            self.projection = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dim, proj_dim),
            )
        elif projection == "linear":
            self.projection = nn.Linear(embed_dim, proj_dim)
        elif projection in (None, "none"):
            self.projection = nn.Identity()
        else:
            raise ValueError("projection must be 'dense', 'linear' or 'none'")

        self.mscl = MixSupConLoss(temperature=temperature, threshold=mix_threshold)

        nn.init.trunc_normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward_features(self, x):
        # (B, C, H, W) -> deep feature r (B, embed_dim)
        tokens, _, _ = self.encoder.forward_tokens(
            x, mask_ratio=0.0, apply_norm=not self.global_pool
        )  # (B, 1 + L, D)
        if self.global_pool:
            r = tokens[:, 1:, :].mean(dim=1)  # GAP over patch tokens
            r = self.fc_norm(r)
        else:
            r = tokens[:, 0]  # class token
        return r

    def forward_projection(self, r):
        # r: (B, D) -> L2-normalised z (B, proj_dim)
        return F.normalize(self.projection(r), dim=-1)

    def forward(self, x, labels=None):
        r = self.forward_features(x)  # (B, D)
        logits = self.head(r)  # (B, num_classes)
        if labels is not None:
            loss = F.cross_entropy(
                logits, labels, label_smoothing=self.label_smoothing
            )
            return torch.argmax(logits, dim=1), logits, loss
        return torch.argmax(logits, dim=1), logits

    def forward_mimic(self, x, labels):
        """One mix-contrastive fine-tuning step (Algorithm 1, lines 8-13).

        x is expected to be the multiview batch of 2B augmented images, labels
        the matching 2B hard labels. Returns predictions, logits, total loss and
        the per-term losses.
        """
        y_onehot = F.one_hot(labels, self.num_classes).float()  # (2B, C)
        x_mix, y_mix, _, _ = mix_batch(
            x, y_onehot, alpha=self.mix_alpha, cutmix_prob=self.cutmix_prob
        )

        r = self.forward_features(x_mix)  # (2B, D)
        logits = self.head(r)  # (2B, C)
        z = self.forward_projection(r)  # (2B, P)

        # Soft-target cross entropy on the mixed labels (Eq. 3 applied to Mix(y))
        log_p = F.log_softmax(logits, dim=-1)
        cls_loss = -(y_mix * log_p).sum(dim=-1).mean()

        mscl_loss = self.mscl(z, y_mix)
        loss = cls_loss + self.mscl_weight * mscl_loss  # Eq. 14

        return (
            torch.argmax(logits, dim=1),
            logits,
            loss,
            {
                "cls": cls_loss.detach(),
                "mscl": mscl_loss.detach(),
                "target": y_mix.argmax(dim=1),  # label dur du melange (Fig. 4)
            },
        )

    @torch.no_grad()
    def load_pretrained_encoder(self, pretrain_model, strict=False):
        """Keep the MIM encoder, drop the decoder (Sec. III-B, first sentence)."""
        if isinstance(pretrain_model, MIMICPretrainModel):
            state = pretrain_model.encoder.state_dict()
        elif isinstance(pretrain_model, VisionTransformer):
            state = pretrain_model.state_dict()
        else:
            state = {
                k[len("encoder.") :]: v
                for k, v in pretrain_model.items()
                if k.startswith("encoder.")
            } or dict(pretrain_model)
        return self.encoder.load_state_dict(state, strict=strict)


# ---------------------------------------------------------------------------
# Layer-wise lr decay (0.65, Sec. IV-B)
# ---------------------------------------------------------------------------


def param_groups_layer_decay(model, base_lr, weight_decay=5e-4, layer_decay=0.65):
    """Assigns a decayed learning rate per ViT depth, no weight decay on 1D params."""
    num_layers = len(model.encoder.blocks) + 1

    def layer_id(name):
        if name.startswith("encoder.patch_embed") or name in (
            "encoder.cls_token",
            "encoder.pos_embed",
        ):
            return 0
        if name.startswith("encoder.blocks."):
            return int(name.split(".")[2]) + 1
        return num_layers

    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lid = layer_id(name)
        decay = 0.0 if param.ndim == 1 else weight_decay
        key = f"layer_{lid}_{'nodecay' if decay == 0.0 else 'decay'}"
        if key not in groups:
            groups[key] = {
                "params": [],
                "weight_decay": decay,
                "lr": base_lr * (layer_decay ** (num_layers - lid)),
            }
        groups[key]["params"].append(param)
    return list(groups.values())


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------

VIT_CONFIGS = {
    "tiny": dict(embed_dim=192, depth=12, num_heads=3),
    "small": dict(embed_dim=384, depth=12, num_heads=6),
    "base": dict(embed_dim=768, depth=12, num_heads=12),
    "large": dict(embed_dim=1024, depth=24, num_heads=16),
    "huge": dict(embed_dim=1280, depth=32, num_heads=16),
}


def get_model(num_classes=7, model_size="base", img_size=224, patch_size=16, **kwargs):
    """Fine-tuning / inference model. Paper backbone: ViT-B/16 at 224x224."""
    if model_size not in VIT_CONFIGS:
        raise ValueError(f"unknown model_size: {model_size}")
    cfg = dict(VIT_CONFIGS[model_size])
    cfg.update(kwargs)
    return MIMICForFER(
        num_classes=num_classes, img_size=img_size, patch_size=patch_size, **cfg
    )


def get_pretrain_model(model_size="base", img_size=224, patch_size=16, **kwargs):
    """Stage-1 masked image modelling model (MAE recipe)."""
    if model_size not in VIT_CONFIGS:
        raise ValueError(f"unknown model_size: {model_size}")
    cfg = dict(VIT_CONFIGS[model_size])
    cfg.update(kwargs)
    return MIMICPretrainModel(img_size=img_size, patch_size=patch_size, **cfg)

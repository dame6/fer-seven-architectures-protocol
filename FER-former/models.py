import math
import re
import zlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import StochasticDepth

CLIP_VOCAB_SIZE = 49408
CLIP_CONTEXT_LENGTH = 77

DEFAULT_CLASS_NAMES = {
    7: ["surprise", "fear", "disgust", "happy", "sad", "angry", "neutral"],
    8: [
        "surprise",
        "fear",
        "disgust",
        "happy",
        "sad",
        "angry",
        "neutral",
        "contempt",
    ],
}

PROMPT_TEMPLATE = "a face image of {}"


def tokenize(prompts, context_length=CLIP_CONTEXT_LENGTH, vocab_size=CLIP_VOCAB_SIZE):
    try:
        import clip

        return clip.tokenize(prompts, context_length=context_length)
    except Exception:
        pass

    sot, eot = vocab_size - 2, vocab_size - 1
    tokens = torch.zeros(len(prompts), context_length, dtype=torch.long)
    for i, prompt in enumerate(prompts):
        words = re.findall(r"[a-z0-9]+", prompt.lower())
        ids = [zlib.crc32(w.encode("utf-8")) % (vocab_size - 2) for w in words]
        ids = [sot] + ids[: context_length - 2] + [eot]
        tokens[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return tokens


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, attn_mask=None):
        B, N, C = x.shape  # (B, N, D)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        if attn_mask is not None:
            attn = attn + attn_mask
        attn = self.attn_drop(attn.softmax(dim=-1))

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)  # (B, N, D)
        return self.proj_drop(self.proj(x))


class Mlp(nn.Module):
    def __init__(self, dim, hidden_dim, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class EncoderBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(
            dim, num_heads, attn_drop=attn_drop, proj_drop=drop
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        self.stochastic_depth = StochasticDepth(drop_path, "row")

    def forward(self, x, attn_mask=None):
        x = x + self.stochastic_depth(self.attn(self.norm1(x), attn_mask))
        x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        return x


class BottleneckIR(nn.Module):
    def __init__(self, in_channel, depth, stride):
        super().__init__()
        if in_channel == depth:
            self.shortcut_layer = nn.MaxPool2d(1, stride)
        else:
            self.shortcut_layer = nn.Sequential(
                nn.Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                nn.BatchNorm2d(depth),
            )
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(in_channel),
            nn.Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
            nn.PReLU(depth),
            nn.Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            nn.BatchNorm2d(depth),
        )

    def forward(self, x):
        return self.res_layer(x) + self.shortcut_layer(x)


class IR50Stem(nn.Module):
    """IR-50 (ResNet-50-IR) backbone pre-trained on Ms-Celeb-1M, truncated after the
    third stage as in TransFER: a 112x112 face yields a 14x14 feature map."""

    def __init__(self, units=(3, 4, 14, 3), dims=(64, 128, 256, 512), out_stage=3):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 64, (3, 3), 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
        )
        blocks = []
        in_channel = 64
        for stage in range(out_stage):
            for unit in range(units[stage]):
                blocks.append(
                    BottleneckIR(in_channel, dims[stage], 2 if unit == 0 else 1)
                )
                in_channel = dims[stage]
        self.body = nn.Sequential(*blocks)
        self.out_channels = in_channel

    def forward(self, x):
        x = self.input_layer(x)  # (B, 64, H, W)
        return self.body(x)  # (B, 256, H/8, W/8)


class MultiGranularityEmbeddingIntegration(nn.Module):
    """MGEI: the crude CNN features are pooled to C x 12 x 12 and then split along the
    spatial dimension into patches of several resolutions (2, 4, 6, 12). Every patch is
    flattened and projected to a common embedding size, giving 36 + 9 + 4 + 1 = 50
    multi-scale tokens (49 local patches plus one global patch)."""

    def __init__(
        self, in_channels, embed_dim=256, grid_size=12, patch_sizes=(2, 4, 6, 12)
    ):
        super().__init__()
        for p in patch_sizes:
            if grid_size % p != 0:
                raise ValueError(f"patch size {p} does not divide grid size {grid_size}")

        self.grid_size = grid_size
        self.patch_sizes = tuple(patch_sizes)
        self.pool = nn.AdaptiveAvgPool2d(grid_size)
        self.projections = nn.ModuleList(
            [nn.Linear(in_channels * p * p, embed_dim) for p in self.patch_sizes]
        )
        self.position_encodings = nn.ModuleList(
            [
                nn.Conv2d(embed_dim, embed_dim, (3, 3), 1, 1, groups=embed_dim)
                for _ in self.patch_sizes
            ]
        )
        self.num_patches = sum((grid_size // p) ** 2 for p in self.patch_sizes)

    def forward(self, x):
        if x.device.type == "mps" and (x.size(-2) % self.grid_size or x.size(-1) % self.grid_size):
            # MPS (GPU Apple) ne gere pas AdaptiveAvgPool2d quand la taille d'entree
            # n'est pas un multiple de la sortie (14x14 -> 12x12 ici) : calcul
            # identique sur CPU pour cette seule operation, gradient conserve.
            x = self.pool(x.cpu()).to(x.device)
        else:
            x = self.pool(x)  # (B, C, 12, 12)
        B = x.size(0)

        tokens = []
        for p, proj, pos in zip(
            self.patch_sizes, self.projections, self.position_encodings
        ):
            g = self.grid_size // p
            patches = F.unfold(x, kernel_size=p, stride=p)  # (B, C*p*p, g*g)
            patches = patches.transpose(1, 2)  # (B, g*g, C*p*p)
            t = proj(patches)  # (B, g*g, D)
            grid = t.transpose(1, 2).reshape(B, -1, g, g)  # (B, D, g, g)
            t = t + pos(grid).flatten(2).transpose(1, 2)  # convolutional position enc.
            tokens.append(t)

        return torch.cat(tokens, dim=1)  # (B, N, D)


class CLIPTextEncoder(nn.Module):
    """Text encoder of CLIP, fine-tuned on the fixed set of textual expression labels
    ("a face image of {expression}"). Token ids come from the official CLIP BPE
    tokenizer when the `clip` package is installed, otherwise from a deterministic
    word-level fallback that keeps the same vocabulary size."""

    def __init__(
        self,
        prompts,
        vocab_size=CLIP_VOCAB_SIZE,
        context_length=CLIP_CONTEXT_LENGTH,
        width=512,
        layers=12,
        num_heads=8,
        embed_dim=512,
    ):
        super().__init__()
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = nn.Parameter(torch.empty(context_length, width))
        self.blocks = nn.ModuleList(
            [
                EncoderBlock(width, num_heads, mlp_ratio=4.0, act_layer=QuickGELU)
                for _ in range(layers)
            ]
        )
        self.ln_final = nn.LayerNorm(width)
        self.text_projection = nn.Parameter(torch.empty(width, embed_dim))

        mask = torch.full((context_length, context_length), float("-inf")).triu(1)
        self.register_buffer("attn_mask", mask[None, None], persistent=False)
        self.register_buffer(
            "token_ids", tokenize(prompts, context_length, vocab_size), persistent=False
        )

        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
        nn.init.normal_(self.text_projection, std=width**-0.5)

    def forward(self):
        ids = self.token_ids  # (M, L)
        x = self.token_embedding(ids) + self.positional_embedding  # (M, L, width)
        for block in self.blocks:
            x = block(x, self.attn_mask)
        x = self.ln_final(x)

        eot = ids.argmax(dim=-1)  # (M,)
        x = x[torch.arange(x.size(0), device=x.device), eot]  # (M, width)
        return x @ self.text_projection  # (M, embed_dim)


class FERFormer(nn.Module):
    """FER-former (arXiv:2303.12997): multi-granularity embedding integration, a hybrid
    self-attention scheme carrying a class token and a steering token, and heterogeneous
    domains-steering supervision against CLIP text features."""

    def __init__(
        self,
        num_classes=7,
        class_names=None,
        prompt_template=PROMPT_TEMPLATE,
        embed_dim=256,
        depth=16,
        num_heads=4,
        mlp_ratio=4.0,
        grid_size=12,
        patch_sizes=(2, 4, 6, 12),
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        text_width=512,
        text_layers=12,
        text_heads=8,
        text_embed_dim=512,
        freeze_text=False,
        fuse_logits=False,
    ):
        super().__init__()

        if class_names is None:
            class_names = DEFAULT_CLASS_NAMES.get(num_classes)
        if class_names is None or len(class_names) != num_classes:
            raise ValueError("class_names must list exactly num_classes expressions")

        self.num_classes = num_classes
        self.class_names = list(class_names)
        self.prompts = [prompt_template.format(name) for name in self.class_names]
        self.fuse_logits = fuse_logits

        self.stem = IR50Stem()
        self.embedding = MultiGranularityEmbeddingIntegration(
            self.stem.out_channels, embed_dim, grid_size, patch_sizes
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.steering_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_drop = nn.Dropout(drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [
                EncoderBlock(
                    embed_dim,
                    num_heads,
                    mlp_ratio=mlp_ratio,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

        self.head = nn.Linear(embed_dim, num_classes)

        self.text_encoder = CLIPTextEncoder(
            self.prompts,
            width=text_width,
            layers=text_layers,
            num_heads=text_heads,
            embed_dim=text_embed_dim,
        )
        self.text_proj = nn.Linear(text_embed_dim, embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

        self.apply(self._init_weights)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.steering_token, std=0.02)
        nn.init.normal_(self.text_encoder.token_embedding.weight, std=0.02)
        nn.init.normal_(self.text_encoder.positional_embedding, std=0.01)
        nn.init.normal_(self.text_encoder.text_projection, std=text_width**-0.5)

        if freeze_text:
            for param in self.text_encoder.parameters():
                param.requires_grad = False

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward_features(self, x):
        x = self.stem(x)  # (B, 256, H/8, W/8)
        x = self.embedding(x)  # (B, 50, D)

        B = x.size(0)
        cls_token = self.cls_token.expand(B, -1, -1)  # (B, 1, D)
        steering_token = self.steering_token.expand(B, -1, -1)  # (B, 1, D)
        z = torch.cat([cls_token, steering_token, x], dim=1)  # (B, 52, D)
        z = self.pos_drop(z)

        for block in self.blocks:
            z = block(z)
        z = self.norm(z)

        return z[:, 0], z[:, 1]  # class token, steering token, both (B, D)

    def forward(self, x, labels=None):
        image_cls, image_steering = self.forward_features(x)

        logits_image = self.head(image_cls)  # (B, M)

        text_features = self.text_proj(self.text_encoder())  # (M, D)
        logits_text = self.logit_scale.exp() * (
            F.normalize(image_steering, dim=-1)
            @ F.normalize(text_features, dim=-1).t()
        )  # (B, M)

        if self.fuse_logits:
            probs = 0.5 * (logits_image.softmax(dim=-1) + logits_text.softmax(dim=-1))
            logits = torch.log(probs.clamp_min(1e-8))
        else:
            logits = logits_image

        if labels is not None:
            loss = F.cross_entropy(logits_image, labels) + F.cross_entropy(
                logits_text, labels
            )
            return torch.argmax(logits, dim=1), logits, loss
        return torch.argmax(logits, dim=1), logits


def get_model(num_classes=7, **kwargs):
    ir50_weights = kwargs.pop("ir50_weights", None)
    net = FERFormer(num_classes=num_classes, **kwargs)

    if ir50_weights is not None:
        state_dict = torch.load(ir50_weights, map_location="cpu")
        for key in ("state_dict", "model", "net"):
            if isinstance(state_dict, dict) and key in state_dict:
                state_dict = state_dict[key]
                break
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

        own_state = net.stem.state_dict()
        matched = {
            k: v
            for k, v in state_dict.items()
            if k in own_state and own_state[k].shape == v.shape
        }
        net.stem.load_state_dict(matched, strict=False)
        print(
            "IR-50 stem: loaded %d/%d tensors from %s"
            % (len(matched), len(own_state), ir50_weights)
        )

    return net

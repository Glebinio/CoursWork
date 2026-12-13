
# Разбиение картинки на патчи и их проекция.
# Attention, MLP и трансформерный блок.
# ViT-энкодер.
# Предиктор для I-JEPA.
# Модель I-JEPA: EMA-энкодер цели и предиктор.
# Вспомогательные функции patchify/unpatchify.
# MAE-бейзлайн с реконструкцией пикселей.
# Линейный классификатор и supervised ViT для сравнения.



import copy

import torch
import torch.nn as nn
import torch.nn.functional as F



# Разбиение на патчи


class PatchEmbed(nn.Module):
    # Режем картинку на патчи и линейно проецируем каждый.

    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=128):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B, C, H, W) — батч картинок
        x = self.proj(x)                  # (B, D, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)
        return x



# Трансформерный блок объединяет два этапа:
# 1. Attention — обмен информацией между всеми видимыми патчами изображения;
# 2. MLP — индивидуальное нелинейное преобразование признаков каждого патча.

class Attention(nn.Module):
    def __init__(self, dim=128, num_heads=4, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim=128, num_heads=4, mlp_ratio=4.0, qkv_bias=True, drop=0.0, attn_drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x




# ViT-энкодер: нарезает изображение на патчи, добавляет позиционные метки
# и прогоняет их через стек трансформерных блоков для извлечения смысловых признаков.


class ViTEncoder(nn.Module):

# Архитектурная конфигурация компактного ViT-энкодера под датасет CIFAR-10:
# - Вход 32x32 разбивается на сетку 8x8 из 64 неперекрывающихся патчей размером 4x4 пикселя;
# - Каждый патч проецируется в вектор признаков размерности D = 128 (embed_dim);
# - Глубина сети — 4 последовательных трансформерных блока с 4 головами внимания (Multi-Head Attention);
# - Общий объём модели — ~0.81 млн обучаемых параметров.


    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=128, depth=4,
                 num_heads=4, mlp_ratio=4.0, drop_rate=0.0):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.depth = depth

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
        )
        self.num_patches = self.patch_embed.num_patches  # 64 для 32x32 с патчами 4x4

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop_rate)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        self.init_weights()

    def init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_module_weights)

    def _init_module_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x, patch_indices=None):

        # Прямой проход энкодера.
        # Если patch_indices=None — обрабатывает все 64 патча (полное изображение).
        # Если переданы индексы (B, N_sub) — отбирает только видимые патчи с их
        # позиционными эмбеддингами, не тратя вычисления на замаскированную область.


        B = x.shape[0]
        tokens = self.patch_embed(x)              
        pos = self.pos_embed.expand(B, -1, -1)    

        if patch_indices is not None:
            B_idx = torch.arange(B, device=x.device).unsqueeze(1).expand(-1, patch_indices.shape[1])
            tokens = tokens[B_idx, patch_indices]
            pos = pos[B_idx, patch_indices]

        x = tokens + pos
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x

    def forward_features(self, x):
        """Прогоняем все патчи и возвращаем усреднённое представление."""
        tokens = self.forward(x, patch_indices=None)  # (B, 64, D)
        return tokens.mean(dim=1)                     # (B, D)


# Предиктор I-JEPA


class JEPAPredictor(nn.Module):

    # Предиктор I-JEPA: по представлениям видимого контекста и позиционным меткам
    # целевых патчей предсказывает их векторные представления в скрытом пространстве.
    # Облегчённая архитектура (2 трансформерных блока, размерность 64–128).



    def __init__(self, in_dim=128, pred_dim=128, depth=2, num_heads=4, mlp_ratio=4.0, num_patches=64):
        super().__init__()
        self.in_dim = in_dim
        self.pred_dim = pred_dim
        self.num_patches = num_patches

        self.proj_in = nn.Linear(in_dim, pred_dim) if in_dim != pred_dim else nn.Identity()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))

        # Позиционные эмбеддинги предиктора.
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, pred_dim))

        self.blocks = nn.ModuleList([
            Block(dim=pred_dim, num_heads=num_heads, mlp_ratio=mlp_ratio)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(pred_dim)
        self.proj_out = nn.Linear(pred_dim, in_dim) if in_dim != pred_dim else nn.Identity()

        self.init_weights()

    def init_weights(self):
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_module_weights)

    def _init_module_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, context_tokens, target_indices):
        """
        context_tokens: (B, N_vis, D_enc) — контекст после энкодера;
        target_indices: (B, N_target) — какие патчи предсказываем.
        """
        B, N_vis, _ = context_tokens.shape
        _, N_target = target_indices.shape

        context_proj = self.proj_in(context_tokens)

        # Целевые mask-токены плюс их позиционные эмбеддинги.
        B_idx = torch.arange(B, device=target_indices.device).unsqueeze(1).expand(-1, N_target)
        target_pos = self.pos_embed.expand(B, -1, -1)[B_idx, target_indices]
        target_tokens = self.mask_token.expand(B, N_target, -1) + target_pos

        # Контекстные токены уже содержат позицию, добавленную энкодером.
        seq = torch.cat([context_proj, target_tokens], dim=1)

        for blk in self.blocks:
            seq = blk(seq)
        seq = self.norm(seq)

        # Оставляем только предсказания для целевых патчей (последние N_target).
        pred_target = seq[:, N_vis:, :]
        pred_target = self.proj_out(pred_target)
        return pred_target


# Модель I-JEPA

class IJEPAModel(nn.Module):
# Архитектура I-JEPA состоит из трёх модулей:
# 1. Контекстный энкодер — обучается градиентами только на видимых патчах;
# 2. Целевой энкодер — кодирует полное изображение без градиентов (веса обновляются через EMA);
# 3. Предиктор — по признакам видимого контекста восстанавливает целевые эмбеддинги скрытых патчей.


    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=128, depth=4,
                 num_heads=4, mlp_ratio=4.0, pred_dim=128, pred_depth=2, ema_momentum=0.996):
        super().__init__()
        self.ema_momentum = ema_momentum

        # Контекстный энкодер.
        self.context_encoder = ViTEncoder(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans,
            embed_dim=embed_dim, depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio
        )

        # Целевой энкодер ( EMA).
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        # Предиктор.
        self.predictor = JEPAPredictor(
            in_dim=embed_dim, pred_dim=pred_dim, depth=pred_depth,
            num_heads=num_heads, mlp_ratio=mlp_ratio,
            num_patches=self.context_encoder.num_patches
        )

    @torch.no_grad()
    def update_target_encoder(self, momentum=None):
        """EMA-обновление весов целевого энкодера."""
        m = self.ema_momentum if momentum is None else momentum
        for p_t, p_c in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            p_t.data.mul_(m).add_(p_c.data, alpha=1.0 - m)

    def forward(self, x, context_indices, target_indices):

    # Аргументы прямого прохода:
    #     x: батч RGB-изображений размером 32x32, форма (B, 3, 32, 32);
    #     context_indices: индексы видимых патчей для энкодера, форма (B, N_vis);
    #     target_indices: индексы скрытых целевых патчей для предсказания, форма (B, N_target).


        B = x.shape[0]

        # Представления цели — без градиентов через target-энкодер.
        with torch.no_grad():
            target_all = self.target_encoder(x)  # (B, 64, D)
            target_norm = F.layer_norm(target_all, (target_all.shape[-1],))
            B_idx = torch.arange(B, device=x.device).unsqueeze(1).expand(-1, target_indices.shape[1])
            target_rep = target_norm[B_idx, target_indices]  # (B, N_target, D)

        # Представления контекста.
        context_rep = self.context_encoder(x, patch_indices=context_indices)  # (B, N_vis, D)

        # Выход предиктора.
        pred_target_rep = self.predictor(context_rep, target_indices)  # (B, N_target, D)

        # Считаем loss (Smooth L1).
        loss = F.smooth_l1_loss(pred_target_rep, target_rep)

        # Косинусное сходство —  для мониторинга.
        cos_sim = F.cosine_similarity(pred_target_rep, target_rep, dim=-1).mean()

        return {
            "loss": loss,
            "cos_sim": cos_sim,
            "pred_rep": pred_target_rep,
            "target_rep": target_rep,
        }


#Вспомогательные функции для пиксельных патчей


def patchify(imgs, patch_size=4):

    # Раскладываем картинку на патчи и вытягиваем пиксели каждого в вектор.

    # imgs: (B, 3, H, W) -> x: (B, L, patch_size**2 * 3)

    p = patch_size
    assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0
    h = w = imgs.shape[2] // p
    x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
    x = torch.einsum("nchpwq->nhwpqc", x)
    x = x.reshape(imgs.shape[0], h * w, p * p * 3)
    return x


def unpatchify(x, patch_size=4, img_size=32):
    """
    Собираем картинку обратно из векторов патчей.

    x: (B, L, patch_size**2 * 3) -> imgs: (B, 3, H, W)
    """
    p = patch_size
    h = w = img_size // p
    assert h * w == x.shape[1]
    x = x.reshape(x.shape[0], h, w, p, p, 3)
    x = torch.einsum("nhwpqc->nchpwq", x)
    imgs = x.reshape(x.shape[0], 3, h * p, w * p)
    return imgs


# MAE-бейзлайн с реконструкцией пикселей


class MAEPixelModel(nn.Module):
    """
    Masked Autoencoder (MAE), который восстанавливает пиксели.

    Энкодер такой же, как у остальных моделей, чтобы сравнение было честным.
    Декодер лёгкий: 2 блока, предсказывает пиксели патчей.
    """

    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=128, depth=4,
                 num_heads=4, mlp_ratio=4.0, decoder_depth=2, norm_pix_loss=True):
        super().__init__()
        self.patch_size = patch_size
        self.img_size = img_size
        self.num_patches = (img_size // patch_size) ** 2
        self.norm_pix_loss = norm_pix_loss

        # Энкодер.
        self.encoder = ViTEncoder(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans,
            embed_dim=embed_dim, depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio
        )

        # Декодер.
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.decoder_blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio)
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(embed_dim)
        self.decoder_pred = nn.Linear(embed_dim, patch_size * patch_size * in_chans, bias=True)

        self.init_weights()

    def init_weights(self):
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.apply(self._init_module_weights)

    def _init_module_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, context_indices, target_indices):
        """
        x: (B, 3, 32, 32)
        context_indices: (B, N_vis)
        target_indices: (B, N_target)
        """
        B = x.shape[0]
        N_vis = context_indices.shape[1]
        N_target = target_indices.shape[1]

        # Кодируем видимые патчи.
        latent = self.encoder(x, patch_indices=context_indices)  # (B, N_vis, D)

        # Готовим mask-токены цели вместе с их позиционными эмбеддингами.
        B_idx = torch.arange(B, device=x.device).unsqueeze(1).expand(-1, N_target)
        target_pos = self.decoder_pos_embed.expand(B, -1, -1)[B_idx, target_indices]
        mask_tokens = self.mask_token.expand(B, N_target, -1) + target_pos

        # Видимому контексту тоже добавляем позиционные эмбеддинги декодера.
        B_idx_vis = torch.arange(B, device=x.device).unsqueeze(1).expand(-1, N_vis)
        context_pos = self.decoder_pos_embed.expand(B, -1, -1)[B_idx_vis, context_indices]
        context_tokens = latent + context_pos

        # Склеиваем последовательность: [контекст, mask-токены].
        seq = torch.cat([context_tokens, mask_tokens], dim=1)

        for blk in self.decoder_blocks:
            seq = blk(seq)
        seq = self.decoder_norm(seq)

        # Предсказываем пиксели только для целевых патчей.
        pred_target_tokens = seq[:, N_vis:, :]
        pred_pixels = self.decoder_pred(pred_target_tokens)  # (B, N_target, 48)

        # Достаём настоящие пиксели целевых патчей.
        target_patches_all = patchify(x, self.patch_size)          # (B, 64, 48)
        target_pixels = target_patches_all[B_idx, target_indices]  # (B, N_target, 48)

        if self.norm_pix_loss:
            mean = target_pixels.mean(dim=-1, keepdim=True)
            var = target_pixels.var(dim=-1, keepdim=True)
            target_norm = (target_pixels - mean) / (var + 1e-6) ** 0.5
            loss = F.mse_loss(pred_pixels, target_norm)
        else:
            loss = F.mse_loss(pred_pixels, target_pixels)

        return {
            "loss": loss,
            "pred_pixels": pred_pixels,
            "target_pixels": target_pixels,
        }



# Оценка представлений и контрольный ориентир:
# - Linear Probe: замороженный предобученный энкодер + обучаемый линейный слой поверх признаков;
# - Supervised ViT: идентичный ViT, обучаемый с нуля напрямую на малых размеченных выборках.


class LinearClassifier(nn.Module):

    # Линейная голова поверх замороженного представления.
    # Принимает усреднённый вектор размерности 128 и выдаёт 10 классов.
   

    def __init__(self, embed_dim=128, num_classes=10):
        super().__init__()
        self.head = nn.Linear(embed_dim, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.01)
        nn.init.constant_(self.head.bias, 0)

    def forward(self, x):
        return self.head(x)


class SupervisedViT(nn.Module):

# Базовый ориентир (baseline) с учителем: архитектурно идентичный ViT-энкодер,
# обучаемый с нуля целиком (end-to-end) напрямую на размеченных подвыборках CIFAR-10.



    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=128,
                 depth=4, num_heads=4, mlp_ratio=4.0, num_classes=10, drop_rate=0.1):
        super().__init__()
        self.encoder = ViTEncoder(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans,
            embed_dim=embed_dim, depth=depth, num_heads=num_heads,
            mlp_ratio=mlp_ratio, drop_rate=drop_rate
        )
        self.head = nn.Linear(embed_dim, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.01)
        nn.init.constant_(self.head.bias, 0)

    def forward(self, x):
        tokens = self.encoder(x)          # (B, 64, D)
        features = tokens.mean(dim=1)     # (B, D)
        logits = self.head(features)
        return logits

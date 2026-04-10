# AR-VAE: Adaptive-Length Autoregressive VAE for Image Compression

## 项目目标

实现一个**信息密度自适应**的图像 tokenizer：将图像编码为**变长**的连续 latent token 序列，简单图像用少量 token，复杂图像用更多 token。整个系统在单张 RTX 4090（24GB）上可训练、可推理。

## 核心设计理念

1. **冻结的 DINOv3 ViT-B 提取 patch features**——不训练视觉 backbone，节省显存
2. **混合注意力 Transformer 自回归生成 latent tokens**——patch 间双向注意力，latent 间因果注意力，latent 可以 cross-attend 所有 patch（类似 DeepSeek-OCR 2 的 DeepEncoder V2）
3. **单调递减的 soft gate 控制有效长度**——通过 sigmoid 累积乘积保证 $g_1 \geq g_2 \geq ... \geq g_T$，gate 的累加值近似有效长度
4. **Transformer Decoder + L1 + LPIPS 重建**——确定性解码，避免 Flow Matching 的训练开销
5. **拉格朗日自适应 $\beta$**——不手调长度惩罚系数，而是设定目标平均长度自动调整

## 关键架构决策（不要随意改动）

| 决策 | 选择 | 原因 |
|---|---|---|
| 视觉 backbone | DINOv3 ViT-B/16，冻结 | 特征质量高，省显存，避免和混合注意力 Transformer 功能重叠 |
| Latent 编码方式 | 自回归（因果 attention） | 与 soft gate 协同，保证截断后表示自洽 |
| Gate 形式 | 单调累积 sigmoid | 内嵌"前重要、后次要"先验，完全可微 |
| Decoder | Transformer + L1 + LPIPS | 确定性、训练快、4090 友好；不用 FM/diffusion |
| 长度控制 | 拉格朗日对偶法（目标长度） | 用直观的 $L_{\text{target}}$ 替代不直观的 $\beta$ |

## 数学公式

**Gate 定义**：

$$g_t = \prod_{i=1}^{t} \sigma(\alpha_i), \quad \alpha_i = \text{Linear}(h_i^{\text{latent}})$$

**Gated latent**：

$$\tilde{z}_t = g_t \cdot z_t$$

**主损失**：

$$\mathcal{L} = \mathcal{L}_{\text{L1}}(x, \hat{x}) + \lambda_p \mathcal{L}_{\text{LPIPS}}(x, \hat{x}) + \beta \cdot \left(\sum_t g_t - L_{\text{target}}\right)$$

**$\beta$ 更新规则**（拉格朗日对偶上升）：

$$\beta \leftarrow \text{clip}\left(\beta + \eta_\beta \cdot (\bar{L} - L_{\text{target}}),\ 0,\ \beta_{\max}\right)$$

其中 $\bar{L} = \frac{1}{B}\sum_{b}\sum_t g_t^{(b)}$ 是 batch 平均有效长度。

**辅助 Matryoshka 损失**（鼓励信息优先级）：

$$\mathcal{L}_{\text{matryoshka}} = \mathbb{E}_{k \sim \text{Uniform}(1, T_{\max})}\left[\mathcal{L}_{\text{L1}}(x, \text{Decode}(\tilde{z}_{1:k})) + \lambda_p \mathcal{L}_{\text{LPIPS}}(x, \text{Decode}(\tilde{z}_{1:k}))\right]$$

每个 step 随机采样一个 $k$，额外做一次前缀重建。

---

## 项目结构

```
ar_vae/
├── configs/
│   └── default.yaml              # 所有超参数
├── models/
│   ├── __init__.py
│   ├── encoder.py                # DINOv3 wrapper（冻结）
│   ├── mixed_attention.py        # 混合注意力 Transformer（核心）
│   ├── gate.py                   # 单调 soft gate
│   ├── decoder.py                # Transformer decoder + pixel head
│   └── ar_vae.py                 # 端到端模型
├── losses/
│   ├── __init__.py
│   ├── perceptual.py             # LPIPS 包装
│   └── ar_vae_loss.py            # 总损失 + 拉格朗日 β 更新
├── data/
│   ├── __init__.py
│   └── imagenet.py               # ImageNet 子集 dataloader
├── train.py                      # 训练入口
├── eval.py                       # 评估：重建质量 vs 有效长度曲线
├── inference.py                  # 推理：自回归生成 + early stop
└── utils/
    ├── __init__.py
    ├── logging.py                # wandb / tensorboard
    └── checkpoint.py
```

---

## 详细实现规范

### 1. `models/encoder.py` — DINOv3 Wrapper

```python
class DINOv3Encoder(nn.Module):
    """
    冻结的 DINOv3 ViT-B/16 特征提取器。
    输入: (B, 3, 224, 224)
    输出: (B, 196, 768) — 只保留 patch tokens，去掉 CLS 和 register tokens
    """
```

**关键要求**：
- 用 `torch.hub.load` 或 HuggingFace `facebook/dinov3-vitb16-pretrain-lvd1689m` 加载权重
- `for p in self.parameters(): p.requires_grad = False`
- forward 时用 `torch.no_grad()` 包裹，进一步省显存
- 输出**只返回 patch tokens**，索引 `[:, 5:, :]`（前 1 个 CLS + 4 个 register）
- 模型放 eval 模式并禁止 dropout

### 2. `models/mixed_attention.py` — 混合注意力 Transformer（核心模块）

这是整个项目的核心。仔细按规范实现。

```python
class MixedAttentionTransformer(nn.Module):
    """
    输入序列: [v_1, ..., v_N, z_1, ..., z_Tmax]
    其中 v_i 是 patch features (N=196), z_t 是 learnable latent query tokens (Tmax=32)
    
    注意力 mask 规则:
        - patch -> patch: 双向 (full)
        - patch -> latent: 不可见
        - latent -> patch: 全部可见
        - latent -> latent: 因果 (lower triangular)
    """
    
    def __init__(
        self,
        patch_dim: int = 768,        # DINOv3 ViT-B 输出维度
        latent_dim: int = 768,       # 内部维度
        num_layers: int = 8,
        num_heads: int = 12,
        ffn_dim: int = 3072,
        max_latent_len: int = 32,
        dropout: float = 0.0,
    ):
        ...
```

**Mask 构造**（务必正确）：

设 $N$ 为 patch 数，$T$ 为 latent 数，序列长度 $L = N + T$。构造布尔 mask（True 表示可以 attend）：

```python
def build_attention_mask(N: int, T: int, device) -> torch.Tensor:
    """
    返回 (L, L) 的 mask，L = N + T
    mask[i, j] = True 表示 query i 可以 attend 到 key j
    """
    L = N + T
    mask = torch.zeros(L, L, dtype=torch.bool, device=device)
    
    # patch -> patch: 双向
    mask[:N, :N] = True
    
    # latent -> patch: 全部可见
    mask[N:, :N] = True
    
    # latent -> latent: 因果（包含自身）
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
    mask[N:, N:] = causal
    
    # patch -> latent: 保持 False（默认）
    return mask
```

**Latent query tokens**：用 `nn.Parameter(torch.randn(1, max_latent_len, latent_dim) * 0.02)` 作为可学习的 latent query 初始化（类似 DETR 的 object queries）。

**位置编码**：
- patch tokens 用 DINOv3 的 RoPE 已经处理了位置（特征里隐含）
- latent tokens 用 learnable position embedding 即可，不需要 RoPE

**输出**：
- `latent_features: (B, Tmax, latent_dim)` — 用于产生 z 和 gate
- `latent_hidden: (B, Tmax, latent_dim)` — 用于 gate head

**注意力实现**：用 PyTorch 内置的 `F.scaled_dot_product_attention` 并传入 `attn_mask`，它会自动用 Flash Attention 后端（如果可用），4090 上能省大量显存。

### 3. `models/gate.py` — 单调 Soft Gate

```python
class MonotonicGate(nn.Module):
    """
    输入: latent_hidden (B, Tmax, dim)
    输出:
        gates: (B, Tmax) — 满足 g_1 >= g_2 >= ... >= g_Tmax
        alphas: (B, Tmax) — 原始 logits（用于诊断）
    """
    
    def __init__(self, dim: int, init_bias: float = 2.0):
        super().__init__()
        self.proj = nn.Linear(dim, 1)
        # 初始化 bias 为正值，使得初始 sigmoid(alpha) ≈ 0.88
        # 这样 g_1 ≈ 0.88, g_32 ≈ 0.88^32 ≈ 0.017
        # 训练初期所有 token 都"半开"，避免一开始就 collapse
        nn.init.constant_(self.proj.bias, init_bias)
        nn.init.normal_(self.proj.weight, std=0.02)
    
    def forward(self, latent_hidden):
        alphas = self.proj(latent_hidden).squeeze(-1)  # (B, Tmax)
        sigmoids = torch.sigmoid(alphas)               # (B, Tmax) ∈ (0, 1)
        # 累积乘积保证单调递减
        gates = torch.cumprod(sigmoids, dim=1)         # (B, Tmax)
        return gates, alphas
```

**注意**：累积乘积在数值上稳定（每个因子在 (0,1)），但梯度可能会随着 t 增大而消失。如果训练后期发现 $g_T$ 总是接近 0、梯度无法流回，可以考虑改用 log 空间累加：`gates = torch.exp(torch.cumsum(F.logsigmoid(alphas), dim=1))`。

### 4. `models/decoder.py` — Transformer Decoder

```python
class PixelDecoder(nn.Module):
    """
    输入:
        z_tilde: (B, Tmax, latent_dim) — gated latent tokens
    输出:
        x_hat: (B, 3, 224, 224)
    
    结构:
        - learnable position queries: (1, 196, dim)
        - 8 层 transformer block，每层包含:
            * cross-attention(queries -> z_tilde)
            * self-attention(queries 间双向)
            * FFN
        - linear head: dim -> 16*16*3
        - reshape 到 (B, 3, 224, 224)
    """
    
    def __init__(
        self,
        latent_dim: int = 768,
        decoder_dim: int = 768,
        num_layers: int = 8,
        num_heads: int = 12,
        num_patches: int = 196,
        patch_size: int = 16,
        ffn_dim: int = 3072,
    ):
        ...
```

**关键点**：
- Cross-attention 时**不需要 mask**——decoder 的每个 query 可以 attend 所有 latent token，因为 gate 已经把"无用 token"的贡献压到接近零
- 不要在 decoder 内做额外的 gate masking，gate 的作用已经在 $\tilde{z}_t = g_t \cdot z_t$ 中体现
- 输出 head 用单层 Linear 即可，不要加非线性
- 最后 reshape 时注意 patch 顺序：(B, 196, 768) → (B, 14, 14, 16, 16, 3) → (B, 3, 224, 224)，使用 `einops.rearrange`

### 5. `models/ar_vae.py` — 端到端模型

```python
class ARVAE(nn.Module):
    def __init__(self, config):
        self.encoder = DINOv3Encoder(...)             # 冻结
        self.mixed_attn = MixedAttentionTransformer(...)
        self.z_proj = nn.Linear(latent_dim, latent_dim)  # latent_hidden -> z
        self.gate = MonotonicGate(latent_dim)
        self.decoder = PixelDecoder(...)
    
    def forward(self, x, prefix_len=None):
        """
        x: (B, 3, 224, 224)
        prefix_len: int or None — 如果给定，只用前 prefix_len 个 latent 重建
        
        返回 dict:
            x_hat: (B, 3, 224, 224)
            z: (B, Tmax, latent_dim)
            z_tilde: (B, Tmax, latent_dim)
            gates: (B, Tmax)
            effective_length: (B,) — sum of gates per sample
        """
        with torch.no_grad():
            patches = self.encoder(x)                  # (B, 196, 768)
        
        latent_hidden = self.mixed_attn(patches)       # (B, Tmax, dim)
        z = self.z_proj(latent_hidden)                 # (B, Tmax, dim)
        gates, alphas = self.gate(latent_hidden)       # (B, Tmax)
        
        z_tilde = z * gates.unsqueeze(-1)              # (B, Tmax, dim)
        
        if prefix_len is not None:
            # 截断到 prefix_len（用于 Matryoshka 辅助 loss）
            z_input = z_tilde.clone()
            z_input[:, prefix_len:] = 0.0
        else:
            z_input = z_tilde
        
        x_hat = self.decoder(z_input)
        
        return {
            "x_hat": x_hat,
            "z": z,
            "z_tilde": z_tilde,
            "gates": gates,
            "alphas": alphas,
            "effective_length": gates.sum(dim=1),
        }
```

### 6. `losses/ar_vae_loss.py` — 总损失 + 拉格朗日 β

```python
class ARVAELoss(nn.Module):
    def __init__(
        self,
        target_length: float = 8.0,         # 目标平均有效长度
        lpips_weight: float = 1.0,
        beta_init: float = 0.0,             # β 初值，从 0 开始
        beta_lr: float = 0.01,              # β 的更新步长
        beta_max: float = 10.0,
        matryoshka_weight: float = 0.5,     # 辅助损失权重
        max_latent_len: int = 32,
    ):
        ...
        self.lpips = LPIPS().eval()
        for p in self.lpips.parameters():
            p.requires_grad = False
        self.register_buffer("beta", torch.tensor(beta_init))
    
    def forward(self, model, x, train: bool = True):
        # 1. 主前向
        out = model(x)
        l1 = F.l1_loss(out["x_hat"], x)
        lpips_val = self.lpips(out["x_hat"], x).mean()
        recon_main = l1 + self.lpips_weight * lpips_val
        
        # 2. Matryoshka 辅助损失（随机前缀）
        k = torch.randint(1, self.max_latent_len, (1,)).item()
        out_k = model(x, prefix_len=k)
        l1_k = F.l1_loss(out_k["x_hat"], x)
        lpips_k = self.lpips(out_k["x_hat"], x).mean()
        recon_matryoshka = l1_k + self.lpips_weight * lpips_k
        
        # 3. 长度惩罚（用当前 β）
        avg_length = out["effective_length"].mean()
        length_penalty = self.beta * (avg_length - self.target_length)
        
        total = recon_main + self.matryoshka_weight * recon_matryoshka + length_penalty
        
        # 4. 更新 β（拉格朗日对偶上升），仅训练时
        if train:
            with torch.no_grad():
                delta = avg_length.detach() - self.target_length
                self.beta.add_(self.beta_lr * delta)
                self.beta.clamp_(0.0, self.beta_max)
        
        return {
            "total": total,
            "recon_main": recon_main,
            "recon_matryoshka": recon_matryoshka,
            "l1": l1,
            "lpips": lpips_val,
            "avg_length": avg_length,
            "beta": self.beta.clone(),
            "length_penalty": length_penalty,
        }
```

**重要**：β 的更新放在 `with torch.no_grad()` 中且**不参与反向传播**——它是对偶变量，在 forward 后用 detached 的统计量更新。

---

## 训练规范

### 配置（`configs/default.yaml`）

```yaml
model:
  patch_dim: 768
  latent_dim: 768
  num_encoder_layers: 8
  num_decoder_layers: 8
  num_heads: 12
  ffn_dim: 3072
  max_latent_len: 32
  num_patches: 196
  patch_size: 16
  image_size: 224

loss:
  target_length: 8.0
  lpips_weight: 1.0
  beta_init: 0.0
  beta_lr: 0.01
  beta_max: 10.0
  matryoshka_weight: 0.5

optim:
  lr: 1.0e-4
  weight_decay: 0.05
  warmup_steps: 2000
  total_steps: 200000
  grad_clip: 1.0

data:
  dataset: imagenet100         # ImageNet 100类子集
  batch_size: 32
  num_workers: 8

train:
  precision: bf16
  gradient_checkpointing: false   # 显存够时关闭，加速训练
  log_every: 50
  eval_every: 2000
  save_every: 5000
```

### 数据

- 用 **ImageNet-100**（100类子集，约 13万张图）做概念验证，免去全量 ImageNet 的下载和训练成本
- 图像预处理：`Resize(256) -> RandomCrop(224) -> RandomHorizontalFlip -> ToTensor -> Normalize(DINOv3 mean/std)`
- DINOv3 的 normalize 参数：`mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`（标准 ImageNet）

### 优化器

- AdamW，betas=(0.9, 0.95)，weight_decay=0.05
- 学习率：1e-4，cosine schedule with warmup
- **冻结的 DINOv3 参数不要传给 optimizer**：`optim_params = [p for p in model.parameters() if p.requires_grad]`
- bf16 混合精度（4090 支持）：用 `torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)`

### 显存优化清单（按需启用）

按以下顺序启用，直到 OOM 解决：

1. 减小 batch size（32 → 16 → 8）
2. 启用 `torch.utils.checkpoint` 在混合注意力 Transformer 和 Decoder 上
3. 减小 `max_latent_len`（32 → 16）
4. 减小 `num_layers`（8 → 6）

### 日志（重要监控指标）

每 50 步记录到 wandb/tensorboard：

- `loss/total`, `loss/recon_main`, `loss/recon_matryoshka`, `loss/l1`, `loss/lpips`
- `metric/avg_length` — 当前 batch 的平均有效长度
- `metric/beta` — 当前 β 值
- `metric/gate_distribution` — gate 的均值分布（每个位置 t 的平均 g_t），画成柱状图
- `metric/gate_std` — gate 的标准差（衡量自适应程度，越大说明模型对不同图像给出不同长度）

**关键诊断**：
- 如果 `avg_length` 一直在 `target_length` 上方且 β 持续增大 → 模型重建质量差，无法压缩，需要降低 `target_length` 或检查模型容量
- 如果 `gate_std` 接近 0 → 所有图像被分配相同长度，自适应失败，需要降低 `matryoshka_weight` 或检查 gate 初始化
- 如果 `gates[:, 0]` 早早降到 0 → gate 坍缩，需要提高 `init_bias`

---

## 评估规范（`eval.py`）

### 1. 重建质量 vs 长度曲线

对验证集每张图，分别用 prefix_len = 1, 2, 4, 8, 16, 32 做重建，记录：

- L1 / LPIPS / PSNR / SSIM
- 画出 quality vs length 的曲线
- 期望看到：曲线单调递减，且边际收益递减（用前几个 token 时质量提升明显，后面平缓）

### 2. 自适应程度验证

把验证集分成"简单图像"和"复杂图像"两组（按 patch features 的方差或 JPEG 压缩比作为复杂度指标），分别统计平均有效长度：

- 期望：简单图像的平均长度 < 复杂图像的平均长度
- 如果两者差距 < 10%，说明自适应失败

### 3. 信息优先级验证

随机打乱 latent token 顺序后重建，对比与原顺序的质量差异：

- 期望：打乱后质量显著下降，说明 token 之间存在顺序依赖
- 如果打乱后质量不变，说明每个 token 编码独立信息，没有形成优先级

### 4. 可视化

- 选 8 张代表性图像（简单/复杂各半），用不同 prefix_len 重建，做成网格图
- 画出每张图的 gate 曲线（横轴 t，纵轴 g_t）

---

## 推理规范（`inference.py`）

```python
@torch.no_grad()
def encode_adaptive(model, x, gate_threshold=0.05):
    """
    自适应编码：返回有效长度 T* 和对应的 latent tokens
    """
    out = model(x)
    gates = out["gates"]                   # (B, Tmax)
    z_tilde = out["z_tilde"]               # (B, Tmax, dim)
    
    # 找到第一个 g_t < threshold 的位置
    below = gates < gate_threshold         # (B, Tmax)
    # 第一个 True 的位置即为 T*
    T_star = below.float().argmax(dim=1)   # (B,)
    # 如果一行全 False，说明所有 g_t 都 >= threshold，T* = Tmax
    all_above = (~below).all(dim=1)
    T_star[all_above] = gates.size(1)
    
    return z_tilde, T_star
```

注意：训练时 forward 是并行 teacher forcing，推理时也并行——因为 mixed attention 的因果 mask 已经保证 latent 之间的依赖关系正确，不需要真的逐步生成。**这是这个架构的一个优势**：训练和推理的计算图相同，无 exposure bias。

---

## 测试要求

实现完成后，必须通过以下 sanity check（写在 `tests/` 下）：

1. **mask 正确性**：构造一个简单的 forward，验证 latent_t 的输出**只依赖** $z_{<t}$ 的输入，不依赖 $z_{>t}$。具体：扰动 $z_{t+1}$ 的输入位置，检查 $z_t$ 的输出是否变化（应该不变）。
2. **Gate 单调性**：随机输入下，验证 `(gates[:, :-1] >= gates[:, 1:]).all()` 始终成立。
3. **重建端到端**：随机输入图像，跑 forward + backward，检查梯度可以正常流到混合注意力 Transformer 和 decoder（DINOv3 部分应该没有梯度）。
4. **变长截断**：验证 `prefix_len=k` 时，decoder 实际只使用了前 k 个 latent token（通过对比 prefix_len=k 和把 z_tilde[k:] 置零的结果）。
5. **β 更新**：跑几个 step，验证当 avg_length > target_length 时 β 增大，反之减小。

---

## 实现顺序（强烈建议按此顺序）

1. **数据流先跑通**：先实现 `DINOv3Encoder` + `imagenet.py`，确认能从 dataloader 拿到 patches `(B, 196, 768)`
2. **混合注意力 Transformer**：实现并通过 mask 正确性测试。这是最容易出错的地方，单独写测试
3. **Gate 模块**：实现并通过单调性测试
4. **Decoder**：实现，先用随机 latent 测试能否重建出"看起来像图像"的输出（不要求质量）
5. **拼装 ARVAE**：跑通端到端 forward
6. **Loss 模块**：先不加 Matryoshka 和 β（设为 0），只用 recon loss 训练 1000 步，验证重建质量在提升
7. **加入 β 自适应**：观察 avg_length 是否收敛到 target_length 附近
8. **加入 Matryoshka**：观察 gate 分布是否出现多样性
9. **完整训练 + 评估**

---

## 常见陷阱

- **DINOv3 输出不要包含 CLS / register tokens**：HuggingFace 接口返回的 `last_hidden_state` 包含所有 tokens，需要手动切片
- **混合注意力 mask 的约定**：PyTorch 的 `scaled_dot_product_attention` 接受的 `attn_mask` 中，`True` 表示**允许** attend（而不是屏蔽）。务必检查文档，弄反会非常隐蔽
- **不要在 mask attention 之外另加 loss mask**：gate 已经在 latent 值上做了 soft mask，decoder 内部不需要再次处理
- **LPIPS 输入范围**：LPIPS 通常要求输入在 [-1, 1] 范围内，而 ImageNet normalize 后的范围不同。需要在传入 LPIPS 前做反 normalize 然后映射到 [-1, 1]
- **β 不要参与梯度**：β 是对偶变量，必须用 `torch.no_grad()` 更新，且不要把它放进 optimizer
- **梯度裁剪**：自回归结构和 cumprod 可能导致梯度不稳定，务必设置 `grad_clip=1.0`
- **Matryoshka 的随机 k**：每个 step 重新采样一个 k，不要在整个 epoch 内固定

---

## 不要做的事情

- 不要把 DINOv3 改成可训练
- 不要在 Decoder 里用 Flow Matching 或 Diffusion（违背设计决策，4090 训不动）
- 不要把 gate 改成离散 stop（违背端到端可微的设计）
- 不要引入 KL 项或把模型改成标准 VAE（之前讨论过，会引入 KL collapse 问题）
- 不要在第一版就追求 ImageNet-1k，先在 ImageNet-100 上跑通
- 不要省略 sanity check 测试，特别是 mask 正确性测试
- 不要下载模型和数据集，本地的计算资源有限仅做代码编写，但是可以跑基础测试
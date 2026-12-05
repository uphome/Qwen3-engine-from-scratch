"""
INT8 权重量化（W8A16：阶段 1 PyTorch 反量化 + 阶段 2 Triton dequant-GEMM）

权重存储为 INT8 + 每输出通道 FP16 scale。前向有两条路径：

- **阶段 2（decode，默认）**：`qwen3/kernels/dequant_gemm.py` 在 Triton
  寄存器里反量化，直接参与 BF16 GEMM；只对“权重大、decode 带宽占比高”的层
  （lm_head、8B 大层）启用。
- **阶段 1（prefill / 小层 / CPU）**：先用 PyTorch 反量化成 BF16，再走
  `F.linear`；实现简单，但会多读写一份临时 BF16 权重。

阶段 1 验证了正确性与显存（常驻约 0.5x）；阶段 2 的目标是消除阶段 1 的
反量化开销。实测阶段 2 相对阶段 1 在 8B 上快 3~5x，但相对 cuBLAS BF16
仍略慢；W8A16 的主要收益仍是显存，不是全面加速（详见 LEARN_10）。

量化公式（对称、per-output-channel）
------------------------------------
对权重矩阵 ``W`` 的每一行 ``W[i, :]``：

    amax_i = max_j |W[i, j]|
    scale_i = max(amax_i / 127, eps)          # 存 FP16
    q[i, j] = clamp(round(W[i, j] / scale_i), -127, 127)   # INT8

反量化：

    W_hat[i, j] = q[i, j] * scale_i

使用 ``[-127, 127]`` 而不是 ``[-128, 127]``：对称量化不引入零点，
省掉 zero-point 的存储与计算；代价是少用一个码点，误差上限仍是
``scale/2``，对 W8A16 可以忽略。

tied embedding
--------------
Qwen3-0.6B/1.7B/4B 的 ``lm_head.weight`` 与 ``embed_tokens.weight`` 是同一个
Parameter。量化时必须让两者共享同一份 ``QuantWeight``：

- ``QuantEmbedding`` 用 ``F.embedding`` 直接 gather INT8 行，再乘 scale；
- ``QuantLinear``（lm_head）用同一份 INT8 权重反量化后做 GEMM。

如果各自量化一份，既浪费显存，又可能出现两份 scale 不一致的隐蔽 bug。
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# 对称 INT8 的正向最大值；负向取 -127，刻意不用 -128。
INT8_MAX = 127
# 全零行 / 极小值的 scale 下限，避免除零；反量化后仍是 0。
_SCALE_EPS = 1e-8


def quantize_int8_per_channel(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """把二维浮点权重量化成对称 INT8（每个输出通道一个 scale）。

    Args:
        weight: ``(out_features, in_features)`` 的浮点张量。

    Returns:
        ``(weight_int8, weight_scale)``：
        - ``weight_int8``: ``(out_features, in_features)``，``torch.int8``；
        - ``weight_scale``: ``(out_features, 1)``，``torch.float16``。
    """
    if weight.dim() != 2:
        raise ValueError(f"权重必须是二维矩阵，收到 shape={tuple(weight.shape)}")

    # 在 FP32 下算 scale / 舍入，避免 BF16 的动态范围与舍入二次误差。
    w = weight.detach().float()
    amax = w.abs().amax(dim=1, keepdim=True)
    scale = (amax / INT8_MAX).clamp_min(_SCALE_EPS)
    q = torch.round(w / scale).clamp_(-INT8_MAX, INT8_MAX).to(torch.int8)
    return q, scale.to(torch.float16)


class QuantWeight(nn.Module):
    """一份可被多个模块共享的量化权重（INT8 + per-channel scale）。

    共享是 tied embedding 的关键：``embed_tokens`` 与 ``lm_head`` 持有同一个
    ``QuantWeight`` 对象，显存里只有一份 INT8 权重和一份 scale。
    """

    def __init__(self, weight_int8: torch.Tensor, weight_scale: torch.Tensor):
        super().__init__()
        if weight_int8.dim() != 2:
            raise ValueError("weight_int8 必须是二维矩阵")
        if weight_scale.shape != (weight_int8.shape[0], 1):
            raise ValueError(
                f"scale shape 应为 {(weight_int8.shape[0], 1)}，"
                f"收到 {tuple(weight_scale.shape)}"
            )
        # register_buffer：跟随 model.to(device) 移动；INT8 不会被 model.to(dtype) 转成浮点。
        self.register_buffer("weight_int8", weight_int8)
        self.register_buffer("weight_scale", weight_scale)

    @classmethod
    def from_weight(cls, weight: torch.Tensor) -> "QuantWeight":
        q, scale = quantize_int8_per_channel(weight)
        return cls(q, scale)

    @property
    def out_features(self) -> int:
        return self.weight_int8.shape[0]

    @property
    def in_features(self) -> int:
        return self.weight_int8.shape[1]

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """返回反量化后的浮点权重。

        默认用 scale 的 dtype（通常是 FP16）；计算时传激活 dtype，
        让 GEMM 的输入/权重 dtype 一致。
        """
        if dtype is None:
            dtype = self.weight_scale.dtype
        return self.weight_int8.to(dtype) * self.weight_scale.to(dtype)

    def storage_bytes(self) -> int:
        """这份权重实际占用的字节数（INT8 + scale）。"""
        return (self.weight_int8.numel() * self.weight_int8.element_size()
                + self.weight_scale.numel() * self.weight_scale.element_size())


class QuantLinear(nn.Module):
    """用 INT8 权重存储、前向时反量化的 ``nn.Linear`` 替代品。

    两条前向路径：

    - **decode（阶段 2）**：M 很小、权重带宽占比高，走
      ``qwen3/kernels/dequant_gemm.py`` 的融合 kernel，避免临时 BF16 权重；
    - **prefill / CPU / 小矩阵（阶段 1 回退）**：先反量化成 BF16，再走
      普通 ``F.linear``。

    是否走融合 kernel 由 ``_use_fused`` 决定；``QWEN3_QUANT_GEMM=pytorch``
    可强制回退做消融。
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        quant_weight: QuantWeight | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        mode: str = "w8a16",
    ):
        super().__init__()
        if mode not in ("w8a16", "w8a8"):
            raise ValueError(f"不支持的 QuantLinear 模式: {mode}")
        self.mode = mode
        self.in_features = in_features
        self.out_features = out_features
        if quant_weight is None:
            # 空权重占位（主要用于测试 / 延迟加载）；初始化为全零。
            q = torch.zeros((out_features, in_features), dtype=torch.int8, device=device)
            scale = torch.full((out_features, 1), _SCALE_EPS, dtype=torch.float16, device=device)
            quant_weight = QuantWeight(q, scale)
        if (quant_weight.out_features, quant_weight.in_features) != (out_features, in_features):
            raise ValueError("quant_weight 的形状与 QuantLinear 的 in/out 不一致")
        self.quant_weight = quant_weight
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear, mode: str = "w8a16") -> "QuantLinear":
        """把一个已加载的 ``nn.Linear`` 原地替换成量化版本。"""
        module = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            quant_weight=QuantWeight.from_weight(linear.weight.data),
            device=linear.weight.device,
            dtype=linear.weight.dtype,
            mode=mode,
        )
        if linear.bias is not None:
            module.bias.data.copy_(linear.bias.data)
        return module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._use_w8a8(x):
            from .kernels.w8a8_gemm import w8a8_linear
            return w8a8_linear(
                x,
                self.quant_weight.weight_int8,
                self.quant_weight.weight_scale,
                self.out_features,
            )
        # 阶段 2：decode（M 很小）走融合 dequant-GEMM；prefill/CPU/带 bias
        # 继续走 PyTorch 反量化，避免在 compute-bound 的 prefill 上引入
        # 反量化指令开销。
        if self._use_fused(x):
            from .kernels.dequant_gemm import dequant_gemm
            return dequant_gemm(
                x,
                self.quant_weight.weight_int8,
                self.quant_weight.weight_scale,
                self.out_features,
            )
        # 阶段 1 回退：反量化到激活 dtype，再做普通 GEMM。
        weight = self.quant_weight.dequantize(x.dtype)
        return F.linear(x, weight, self.bias)

    def _use_w8a8(self, x: torch.Tensor) -> bool:
        if self.mode != "w8a8":
            return False
        if os.environ.get("QWEN3_QUANT_GEMM", "triton").lower() == "pytorch":
            return False
        if not x.is_cuda or x.dtype != torch.bfloat16 or self.bias is not None:
            return False
        if x.shape[-1] != self.in_features:
            return False
        # 先只对 decode（S=1）启用 W8A8：prefill 的 KV 必须尽量准，
        # 否则后续 decode 会沿着错误的 KV 一路发散；prefill 回退 W8A16。
        return x.dim() >= 2 and x.shape[-2] == 1

    def _use_fused(self, x: torch.Tensor) -> bool:
        if self.mode not in ("w8a16", "w8a8"):
            return False
        if os.environ.get("QWEN3_QUANT_GEMM", "triton").lower() == "pytorch":
            return False
        if not x.is_cuda or x.dtype != torch.bfloat16 or self.bias is not None:
            return False
        if x.shape[-1] != self.in_features:
            return False
        # 只对 decode 步生效：最后一维之前是序列维，decode 的 S=1；
        # prefill 的 S>1 继续走 PyTorch 反量化，避免在 compute-bound 的
        # prefill 上引入融合 kernel 的 tile 开销。
        if x.dim() < 2 or x.shape[-2] != 1:
            return False
        max_m = int(os.environ.get("QWEN3_QUANT_GEMM_MAX_M", "64"))
        if x.numel() // self.in_features > max_m:
            return False
        # 小矩阵上 Triton 的 tile 启动/占用不如 cuBLAS，阶段 2 只对
        # “权重大、decode 带宽占比高”的层走融合 kernel（lm_head / 8B 大层）。
        min_elems = int(os.environ.get("QWEN3_QUANT_GEMM_MIN_ELEMS", "16000000"))
        return self.out_features * self.in_features >= min_elems

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, quant=int8/per-channel, mode={self.mode}")


class QuantEmbedding(nn.Module):
    """INT8 查表版 ``nn.Embedding``。

    与 ``QuantLinear`` 的区别：embedding 只取少数几行，没必要把整个词表
    反量化。直接 gather INT8 行，再乘对应行的 scale，带宽只有
    ``num_tokens × hidden``，不会读写整个词表。
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        quant_weight: QuantWeight,
        padding_idx: int | None = None,
        out_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if (quant_weight.out_features, quant_weight.in_features) != (num_embeddings, embedding_dim):
            raise ValueError("quant_weight 的形状与 QuantEmbedding 不一致")
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.quant_weight = quant_weight
        # 记录量化前的权重 dtype；前向输出用它，保证和模型其余部分一致。
        # （不用 self.quant_weight.weight_scale.dtype：model.to(dtype) 可能把它改掉。）
        self.out_dtype = out_dtype or torch.bfloat16

    @classmethod
    def from_embedding(cls, embedding: nn.Embedding) -> "QuantEmbedding":
        return cls(
            embedding.num_embeddings,
            embedding.embedding_dim,
            QuantWeight.from_weight(embedding.weight.data),
            padding_idx=embedding.padding_idx,
            out_dtype=embedding.weight.dtype,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # gather 只读被选中的行：INT8 权重 → 乘该行 scale → 模型 dtype。
        q = F.embedding(input_ids, self.quant_weight.weight_int8, self.padding_idx)
        scale = F.embedding(input_ids, self.quant_weight.weight_scale)
        return q.to(self.out_dtype) * scale.to(self.out_dtype)

    def extra_repr(self) -> str:
        return (f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
                f"padding_idx={self.padding_idx}, quant=int8/per-row")


def is_quantized(model: nn.Module) -> bool:
    """模型里是否已经有量化层。"""
    return any(isinstance(m, (QuantLinear, QuantEmbedding)) for m in model.modules())


def quantized_weight_bytes(model: nn.Module) -> int:
    """所有量化权重占用的字节数（共享的 ``QuantWeight`` 只算一次）。"""
    seen: set[int] = set()
    total = 0
    for module in model.modules():
        qw = getattr(module, "quant_weight", None)
        if isinstance(qw, QuantWeight) and id(qw) not in seen:
            seen.add(id(qw))
            total += qw.storage_bytes()
    return total


def count_parameters(model: nn.Module) -> int:
    """参数个数（量化权重按 INT8 张量的元素数计入，共享只算一次）。

    量化后 ``model.parameters()`` 里不再包含 Linear/Embedding 权重
    （它们是 buffer），直接用它会严重低估模型规模；这个函数把量化权重补回来。
    """
    total = sum(p.numel() for p in model.parameters())
    seen: set[int] = set()
    for module in model.modules():
        qw = getattr(module, "quant_weight", None)
        if isinstance(qw, QuantWeight) and id(qw) not in seen:
            seen.add(id(qw))
            total += qw.weight_int8.numel()
    return total


def _replace_linears(module: nn.Module, mode: str = "w8a16") -> int:
    """递归把子模块里的 ``nn.Linear`` 换成 ``QuantLinear``，返回替换数量。"""
    count = 0
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, QuantLinear.from_linear(child, mode=mode))
            count += 1
        else:
            count += _replace_linears(child, mode)
    return count


def quantize_model(
    model: nn.Module,
    mode: str = "int8",
    *,
    quantize_embedding: bool = True,
    quantize_lm_head: bool = True,
) -> dict:
    """把已加载权重的模型转换成 INT8 量化版本（原地修改）。

    Args:
        model: ``Qwen3ForCausalLM``（或任何带 ``config`` / ``model.layers`` 的结构）。
        mode: ``"int8"``（W8A16）或 ``"w8a8"``（权重/激活 INT8）。
        quantize_embedding: 是否量化 ``embed_tokens``。
        quantize_lm_head: 是否量化 ``lm_head``（tied 时与 embedding 一起处理）。

    Returns:
        统计信息 dict：``mode`` / ``tied`` / ``linears`` / ``embedding`` / ``lm_head``。
    """
    mode = (mode or "none").lower()
    if mode not in ("int8", "w8a8"):
        raise ValueError(f"不支持的量化模式: {mode}（支持 int8 / w8a8）")
    linear_mode = "w8a8" if mode == "w8a8" else "w8a16"
    # lm_head 对 logits 最敏感；W8A8 激活量化在 8B 上会让贪心 token 漂移。
    # 所以 w8a8 模式只让 decoder 走 W8A8，lm_head 仍走 W8A16（融合 kernel）。
    head_mode = "w8a16"
    if is_quantized(model):
        raise ValueError("模型已经量化过，不能重复 quantize_model")

    config = getattr(model, "config", None)
    embed = model.model.embed_tokens
    lm_head = model.lm_head
    tied = (
        getattr(config, "tie_word_embeddings", False)
        and lm_head.weight is embed.weight
    )

    info = {
        "mode": mode,
        "tied": tied,
        "linears": 0,
        "embedding": False,
        "lm_head": False,
    }

    if tied and (quantize_embedding or quantize_lm_head):
        # tied：只量化一次，embed 与 lm_head 共享同一个 QuantWeight。
        shared = QuantWeight.from_weight(embed.weight.data)
        model.model.embed_tokens = QuantEmbedding(
            embed.num_embeddings,
            embed.embedding_dim,
            shared,
            padding_idx=embed.padding_idx,
            out_dtype=embed.weight.dtype,
        )
        model.lm_head = QuantLinear(
            embed.embedding_dim,
            embed.num_embeddings,
            bias=False,
            quant_weight=shared,
            mode=head_mode,
        )
        info["embedding"] = True
        info["lm_head"] = True
    else:
        if quantize_embedding:
            model.model.embed_tokens = QuantEmbedding.from_embedding(embed)
            info["embedding"] = True
        if quantize_lm_head:
            model.lm_head = QuantLinear.from_linear(lm_head, mode=head_mode)
            info["lm_head"] = True

    # decoder 里的 qkv_proj / o_proj / gate_up_proj / down_proj 全部量化。
    # 只遍历 layers：embed / lm_head 已经处理，避免重复替换。
    info["linears"] = _replace_linears(model.model.layers, linear_mode)
    if mode == "w8a8" and os.environ.get("QWEN3_W8A8_SCOPE", "all") == "ffn":
        # 实验：只让 FFN 走 W8A8，attention 保持 W8A16（更保守的精度/速度折中）
        for layer in model.model.layers:
            for name, child in layer.named_modules():
                if isinstance(child, QuantLinear):
                    if name in ("gate_up_proj", "down_proj"):
                        child.mode = "w8a8"
                    else:
                        child.mode = "w8a16"
    return info

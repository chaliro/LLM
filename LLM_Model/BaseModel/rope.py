import torch
import torch.nn as nn
import math

# 我是否可以这么理解，所谓的旋转编码简单来说就是，由于qk矩阵每轮都会变化，
# 每轮和旋转矩阵相乘之后就可以获取每两个位置的距离信息，至于评率不同其实就是
# 让qk矩阵的部分感受不同的位置空间，但是相对位置不变，其实可以理解为一种确定的
# 绝对编码，只是由于e的指数函数的信息，这种形式的绝对编码可以无限通过指数+1的方
# 式无限 延长，假设我的数据token恒定小于100，那么我也可以用阿
# 拉伯数字1000，10000...等来表示旋转矩阵，我知道这效果肯定不好，但是只是个类比
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    """
    预计算频率张量用于旋转位置编码
    Args:
        dim: 嵌入维度
        end: 最大序列长度
        theta: 旋转角度基数
    Returns:
        freqs_cis: 复数形式的旋转矩阵 (end, dim//2)
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)  # 位置序列
    freqs = torch.outer(t, freqs)  # 外积得到频率矩阵
    #torch.polar(abs, angle) 创建复数：abs * e^(i * angle)

    #因为 abs = 1，所以就是：e^(i * angle) = cos(angle) + i * sin(angle)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # 转换为复数形式
    return freqs_cis

def apply_rotary_emb(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> torch.Tensor:
    """
    应用旋转位置编码到输入张量
    Args:
        x: 输入张量 (..., seq_len, head_dim)
        freqs_cis: 预计算的旋转矩阵 (seq_len, head_dim//2)
    Returns:
        旋转后的张量
    """
    x_ = x.float()
    seq_len = x_.shape[-2]
    head_dim = x_.shape[-1]

    # 确保freqs_cis的维度与head_dim匹配
    #8x32
    if freqs_cis.shape[-1] != head_dim // 2:
        # 重新计算匹配的freqs_cis
        device = freqs_cis.device
        freqs_cis = precompute_freqs_cis(head_dim, seq_len).to(device)
    #
    x_ = x_.reshape(*x.shape[:-1], -1, 2)  # 将最后维度分成实部和虚部
    x_ = torch.view_as_complex(x_)  # 转换为复数形式
    freqs_cis = freqs_cis[-seq_len:]  # 选择与序列长度匹配的部分
    x_out = torch.view_as_real(x_ * freqs_cis)  # 应用旋转并转换回实数
    x_out = x_out.reshape(*x.shape)  # 恢复原始形状
    return x_out.type_as(x)

class RotaryEmbedding(nn.Module):
    """
    旋转位置编码层
    """
    def __init__(self, dim: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.register_buffer(
            "freqs_cis", precompute_freqs_cis(dim, max_seq_len, theta), persistent=False
        )

    def forward(self, x: torch.Tensor, seq_len: int):
        """
        Args:
            x: 输入张量 (..., seq_len, dim)
            seq_len: 实际序列长度
        Returns:
            旋转后的张量
        """
        assert seq_len <= self.max_seq_len, "序列长度超过预计算的最大长度"
        return apply_rotary_emb(x, self.freqs_cis[:seq_len])
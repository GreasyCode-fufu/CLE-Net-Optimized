"""The selected CLE-Net architecture and its calibrated four-view inference."""
import torch
from torch import nn
from torch.nn import functional as F

from models.convnext import Block, ConvNeXt


class _PFECore(nn.Module):
    """PFESA 的边缘+结构双注意力核心。无参数、逐位置门控, 输出 0~1 权重图。"""
    def __init__(self, base_ratio=0.1):
        super().__init__()
        self.base_ratio = base_ratio
        self.eps = 1e-5

    def _low_mask(self, h, w, device):
        r = self.base_ratio * min(h, w) / max(h, w)
        y = torch.linspace(-1, 1, h, device=device)
        x = torch.linspace(-1, 1, w, device=device)
        gy, gx = torch.meshgrid(y, x, indexing="ij")
        return torch.exp(-(gy ** 2 + gx ** 2) / (2 * r ** 2))  # (H,W)



class StripBranch(nn.Module):
    """AAAI2026 StripConv 的并联分支形态: 5x5 dw + 1x19 + 19x1 dw + 1x1, 输出残差图。

    死锁修复(见 GATE_DIAGNOSIS.md): 末层 c3 零初始化 => 初始 S(x)=0, 分支与骨干
    严格恒等; 但 c3 的梯度 = dL/dy @ (c2c1c0(x))^T 非零, 故 c3 先被训练, 内部层随后
    解锁(ReZero/ControlNet 式渐进解锁), 不再依赖一个会被 wd 按死的外部标量门。
    """
    def __init__(self, dim, k2=19):
        super().__init__()
        self.c0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.c1 = nn.Conv2d(dim, dim, (1, k2), padding=(0, k2 // 2), groups=dim)
        self.c2 = nn.Conv2d(dim, dim, (k2, 1), padding=(k2 // 2, 0), groups=dim)
        self.c3 = nn.Conv2d(dim, dim, 1)
        nn.init.zeros_(self.c3.weight)
        nn.init.zeros_(self.c3.bias)

    def forward(self, x):
        a = self.c3(self.c2(self.c1(self.c0(x))))
        return a


class CLENetBlock(Block):
    """ConvNeXt Block, 可在同一块内同时承载 EGB(乘性边缘门控) 与 SCG(零初始化条带残差)。

    修复 _swap 覆盖 bug(GATE_DIAGNOSIS.md Q01): 旧 CLENet 用两次整 stage 替换, 后装的
    SCGBlock 把同 stage 的 EGBBlock 覆盖, 导致组合网络中 EGB/ESA 实际只剩 stage1。
    现改为单一块类按标志位叠加, stage2/3 可同时持有 EGB+SCG, 组合=各单点的真叠加。
    """
    def __init__(self, dim, use_egb=False, use_scg=False, drop_rate=0.,
                 layer_scale_init_value=1e-6, base_ratio=0.1, k2=19):
        super().__init__(dim, drop_rate, layer_scale_init_value)
        self.use_egb = use_egb
        self.use_scg = use_scg
        if use_egb:
            self.egb = _PFECore(base_ratio)
            self.egb_g = nn.Parameter(torch.zeros(1))           # 标量门: 高 lr 组训练
        if use_scg:
            self.scg = StripBranch(dim, k2)                     # c3 零初始化 => 恒等

    def forward(self, x):
        shortcut = x
        x = self.dwconv(x)
        if self.use_egb:
            x = x + self.egb_g * self.egb(x) * x                # EGB 乘性自调制
        if self.use_scg:
            x = x + self.scg(x)                                 # SCG 加性残差
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        return shortcut + self.drop_path(x)


class FinalPFESA(_PFECore):
    """Low-band standardization and optional shallow Scharr confirmation."""

    def __init__(self, use_scharr):
        super().__init__()
        self.use_scharr = use_scharr
        if use_scharr:
            horizontal = torch.tensor([[3., 0., -3.], [10., 0., -10.], [3., 0., -3.]])
            self.register_buffer("scharr_kernel", torch.stack((horizontal, horizontal.T))[:, None] / 32,
                                 persistent=False)

    def forward(self, feat):
        x = feat.float()
        dims = (-2, -1)
        spectrum = torch.fft.fftshift(torch.fft.fftn(x, dim=dims), dim=dims)
        mask = self._low_mask(*x.shape[-2:], x.device)
        low = torch.fft.ifftn(torch.fft.ifftshift(spectrum * mask, dim=dims), dim=dims).abs()
        high = torch.fft.ifftn(torch.fft.ifftshift(spectrum * (1 - mask), dim=dims), dim=dims).abs()
        energy = low.square()
        centered = energy - energy.mean(dim=dims, keepdim=True)
        variance = energy.var(dim=dims, keepdim=True) + self.eps
        structure = torch.lerp(torch.sigmoid(centered / variance),
                               torch.sigmoid(centered / variance.sqrt()), 1.0)
        edge = (high - high.mean(dim=dims, keepdim=True)).square() / (
            high.var(dim=dims, keepdim=True) + self.eps
        )
        if self.use_scharr:
            batch, channels, h, w = x.shape
            gradients = F.conv2d(F.pad(x.reshape(-1, 1, h, w), (1, 1, 1, 1), mode="reflect"),
                                 self.scharr_kernel)
            magnitude = gradients.abs().sum(dim=1).reshape(batch, channels, h, w)
            mean = magnitude.mean(dim=dims, keepdim=True)
            agreement = (magnitude - mean) / (magnitude + mean + self.eps)
            edge = edge * (1 + 0.5 * agreement)
        return torch.sigmoid(structure + edge)


class OptimizedCLENet(ConvNeXt):
    def __init__(self, num_classes=3):
        if num_classes != 3:
            raise ValueError("The optimized checkpoint uses three CLE classes")
        widths = [96, 192, 384, 768]
        super().__init__(depths=[3, 3, 9, 3], dims=widths, num_classes=num_classes)
        for index in (1, 2, 3):
            blocks = []
            for original in self.stages[index]:
                block = CLENetBlock(dim=widths[index], use_egb=True, use_scg=index >= 2)
                block.load_state_dict(original.state_dict(), strict=False)
                block.egb = FinalPFESA(use_scharr=index == 1)
                blocks.append(block)
            self.stages[index] = nn.Sequential(*blocks)
        self.register_buffer("fitted_class_bias", torch.zeros(num_classes))

    def forward(self, x):
        original_forward = super().forward
        probabilities = 0.5 * torch.softmax(original_forward(x).float(), dim=1)
        for dims in ((-1,), (-2,), (-2, -1)):
            probabilities += (1 / 6) * torch.softmax(original_forward(x.flip(dims)).float(), dim=1)
        return probabilities.clamp_min(1e-30).log() + self.fitted_class_bias

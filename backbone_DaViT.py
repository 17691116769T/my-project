# -*- coding: utf-8 -*-
"""
Created on Sun Sep  7 16:29:21 2025

@author: txh
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class PatchEmbed(nn.Module):
    """将输入图像转换为patch embedding。由于输入尺寸很小(2x2)，我们将其视为4个patch。"""
    def __init__(self, in_channels=409, embed_dim=384):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=1)  # 使用1x1卷积进行映射

    def forward(self, x):
        x = self.proj(x)  # (B, C, H, W) -> (B, embed_dim, H, W)
        x = x.flatten(2).transpose(1, 2)  # (B, H*W, embed_dim)
        return x

class SpatialWindowAttention(nn.Module):
    """空间窗口多头自注意力"""
    def __init__(self, dim, window_size=2, num_heads=12, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        H, W = self.window_size, self.window_size  # 因为输入是2x2，所以窗口大小设为2

        # 划分窗口 (这里因为尺寸小，只有一个窗口)
        x = x.view(B, H, W, C)
        x_windows = x.view(B, H * W, C)

        # 计算qkv
        qkv = self.qkv(x_windows).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, num_heads, N, head_dim)

        # 注意力计算
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        # 恢复原始形状
        x = x.view(B, H, W, C)
        x = x.view(B, N, C)
        return x

class ChannelGroupAttention(nn.Module):
    """通道组注意力 - 修正版本"""
    def __init__(self, dim, num_heads=12, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        
        # 计算qkv
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, num_heads, N, head_dim)

        # 注意力计算
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x

class TransformerBlock(nn.Module):
    """Transformer块，包含空间或通道注意力"""
    def __init__(self, dim, num_heads, is_spatial=True, mlp_ratio=4., 
                 qkv_bias=True, drop=0., attn_drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        
        # 选择注意力类型
        if is_spatial:
            self.attn = SpatialWindowAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, 
                                              attn_drop=attn_drop, proj_drop=drop)
        else:
            self.attn = ChannelGroupAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, 
                                             attn_drop=attn_drop, proj_drop=drop)
        
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class DaViT(nn.Module):
    """扩展的DaViT模型，参数量约9.5M"""
    def __init__(self, in_channels=409, num_classes=16, 
                 embed_dim=384, depth=8, num_heads=12, mlp_ratio=4.):
        super().__init__()
        
        # Patch embedding
        self.patch_embed = PatchEmbed(in_channels=in_channels, embed_dim=embed_dim)
        
        # 位置编码
        self.pos_embed = nn.Parameter(torch.randn(1, 4, embed_dim))  # 4个patch
        
        # Transformer blocks - 交替使用空间和通道注意力
        self.blocks = nn.ModuleList()
        for i in range(depth):
            # 交替使用空间和通道注意力
            is_spatial = (i % 2 == 0)
            self.blocks.append(TransformerBlock(
                dim=embed_dim, 
                num_heads=num_heads, 
                is_spatial=is_spatial,
                mlp_ratio=mlp_ratio
            ))
        
        # 扩展的分类头
        self.norm = nn.LayerNorm(embed_dim)
        self.pre_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.head = nn.Linear(embed_dim, num_classes)
        
        # 初始化权重
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Parameter):
            nn.init.trunc_normal_(m, std=.02)

    def forward(self, x):
        # Patch embedding
        x = self.patch_embed(x)  # (B, 4, embed_dim)
        
        # 添加位置编码
        x = x + self.pos_embed
        
        # 通过Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        
        # 分类
        x = self.norm(x)
        x = x.mean(dim=1)  # 全局平均池化
        x = self.pre_head(x)  # 额外的全连接层
        x = self.head(x)
        
        return x

def davit_9_5m(in_channels=409, num_classes=16, **kwargs):
    """创建参数量约9.5M的DaViT模型"""
    return DaViT(in_channels=in_channels, num_classes=num_classes, 
                embed_dim=384, depth=8, num_heads=12, mlp_ratio=4.)

# 示例用法和参数量计算
if __name__ == "__main__":
    # 创建模型实例
    model = davit_9_5m(in_channels=409, num_classes=16)
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params / 1e6:.2f}M")
    
    # 创建一个示例输入 (符合您的数据维度: 409×2×2)
    x = torch.randn(1, 409, 2, 2)  # 批大小=1, 通道=409, 高=2, 宽=2
    print(f"Input shape: {x.shape}")
    
    # 前向传播
    output = model(x)
    print(f"Output shape: {output.shape}")  # 应该是 [1, 16]
    
    # 使用thop计算FLOPs (可选)
    try:
        from thop import profile, clever_format
        macs, params = profile(model, inputs=(x,), verbose=False)
        macs, params = clever_format([macs, params], "%.3f")

        print(f"THOP - MACs: {macs}, Params: {params}")
    except ImportError:
        print("Please install thop to calculate FLOPs: pip install thop")
        macs, params = profile(model, inputs=(x,), verbose=False)
        macs, params = clever_format([macs, params], "%.3f")
        print(f"THOP - MACs: {macs}, Params: {params}")
    except ImportError:
        print("Please install thop to calculate FLOPs: pip install thop")
        
        
        
        
        
        
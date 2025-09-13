# -*- coding: utf-8 -*-
"""
Created on Sun Sep  7 16:29:21 2025

@author: txh
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return F.relu(x, inplace=True)

class InceptionModuleA(nn.Module):
    """扩展的Inception模块A，增加通道数以提高参数量"""
    def __init__(self, in_channels):
        super(InceptionModuleA, self).__init__()
        # 分支1: 1x1卷积
        self.branch1 = BasicConv2d(in_channels, 128, kernel_size=1)
        
        # 分支2: 1x1卷积 -> 3x3卷积
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channels, 96, kernel_size=1),
            BasicConv2d(96, 128, kernel_size=3, padding=1)
        )
        
        # 分支3: 1x1卷积 -> 3x3卷积 -> 3x3卷积
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channels, 96, kernel_size=1),
            BasicConv2d(96, 128, kernel_size=3, padding=1),
            BasicConv2d(128, 128, kernel_size=3, padding=1)
        )
        
        # 分支4: 平均池化 -> 1x1卷积
        self.branch_pool = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            BasicConv2d(in_channels, 128, kernel_size=1)
        )

    def forward(self, x):
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch_pool = self.branch_pool(x)
        
        outputs = [branch1, branch2, branch3, branch_pool]
        return torch.cat(outputs, 1)  # 输出通道数: 128*4 = 512

class InceptionModuleB(nn.Module):
    """扩展的Inception模块B，使用非对称卷积"""
    def __init__(self, in_channels):
        super(InceptionModuleB, self).__init__()
        # 分支1: 1x1卷积
        self.branch1 = BasicConv2d(in_channels, 192, kernel_size=1)
        
        # 分支2: 1x1卷积 -> 1x7卷积 -> 7x1卷积
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channels, 128, kernel_size=1),
            BasicConv2d(128, 160, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(160, 192, kernel_size=(7, 1), padding=(3, 0))
        )
        
        # 分支3: 1x1卷积 -> 7x1卷积 -> 1x7卷积 -> 7x1卷积 -> 1x7卷积
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channels, 128, kernel_size=1),
            BasicConv2d(128, 160, kernel_size=(7, 1), padding=(3, 0)),
            BasicConv2d(160, 160, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(160, 160, kernel_size=(7, 1), padding=(3, 0)),
            BasicConv2d(160, 192, kernel_size=(1, 7), padding=(0, 3))
        )
        
        # 分支4: 平均池化 -> 1x1卷积
        self.branch_pool = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            BasicConv2d(in_channels, 192, kernel_size=1)
        )

    def forward(self, x):
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch_pool = self.branch_pool(x)
        
        outputs = [branch1, branch2, branch3, branch_pool]
        return torch.cat(outputs, 1)  # 输出通道数: 192*4 = 768

class InceptionModuleC(nn.Module):
    """更复杂的Inception模块C，进一步增加参数量"""
    def __init__(self, in_channels):
        super(InceptionModuleC, self).__init__()
        # 分支1: 1x1卷积
        self.branch1 = BasicConv2d(in_channels, 256, kernel_size=1)
        
        # 分支2: 1x1卷积 -> 1x3卷积 -> 3x1卷积
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channels, 192, kernel_size=1),
            BasicConv2d(192, 224, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(224, 256, kernel_size=(3, 1), padding=(1, 0))
        )
        
        # 分支3: 1x1卷积 -> 3x3卷积 -> 1x3卷积 -> 3x1卷积
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channels, 192, kernel_size=1),
            BasicConv2d(192, 192, kernel_size=3, padding=1),
            BasicConv2d(192, 224, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(224, 256, kernel_size=(3, 1), padding=(1, 0))
        )
        
        # 分支4: 平均池化 -> 1x1卷积
        self.branch_pool = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            BasicConv2d(in_channels, 256, kernel_size=1)
        )

    def forward(self, x):
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch_pool = self.branch_pool(x)
        
        outputs = [branch1, branch2, branch3, branch_pool]
        return torch.cat(outputs, 1)  # 输出通道数: 256*4 = 1024

class InceptionV4_7M(nn.Module):
    """参数量约7M的Inception-v4变种，适配409×2×2输入"""
    def __init__(self, in_channels=409, num_classes=16):
        super(InceptionV4_7M, self).__init__()
        
        # 初始卷积层 - 进一步增加通道数
        self.stem = nn.Sequential(
            BasicConv2d(in_channels, 512, kernel_size=3, padding=1),  # 保持2x2尺寸
            BasicConv2d(512, 512, kernel_size=3, padding=1),          # 保持2x2尺寸
            nn.Dropout2d(0.1)
        )
        
        # 更多Inception模块序列
        self.inception_blocks = nn.Sequential(
            InceptionModuleA(512),    # 输出: 512×2×2
            InceptionModuleA(512),    # 输出: 512×2×2
            InceptionModuleA(512),    # 输出: 512×2×2
            nn.Dropout2d(0.2),
            
            InceptionModuleB(512),    # 输出: 768×2×2
            InceptionModuleB(768),    # 输出: 768×2×2
            InceptionModuleB(768),    # 输出: 768×2×2
            nn.Dropout2d(0.2),
            
            InceptionModuleC(768),    # 输出: 1024×2×2
            InceptionModuleC(1024),   # 输出: 1024×2×2
            nn.Dropout2d(0.2),
        )
        
        # 最终分类器 - 增加更多全连接层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)
        
        # 扩展的分类器
        self.classifier = nn.Sequential(
            nn.Linear(1024, 1024),    # 大幅增加参数量
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),     
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),      
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),      
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.inception_blocks(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

# 示例用法和参数量计算
if __name__ == "__main__":
    # 创建模型实例
    model = InceptionV4_7M(in_channels=409, num_classes=16)
    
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
    
    import hiddenlayer as hl
    # 设置使用 pydot 作为后端

    # 构建可视化图
    hl_graph = hl.build_graph(model, torch.zeros([1, 409, 2, 2]))
    
    # 设置图形格式
    hl_graph.theme = hl.graph.THEMES["blue"].copy()

    # 保存为图片文件
    hl_graph.save("inception_v4_7m_architecture", format="png")
        
        
        
        
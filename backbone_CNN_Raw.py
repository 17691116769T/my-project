# -*- coding: utf-8 -*-
"""
Created on Sun Sep  7 16:29:21 2025

@author: txh
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicConvNet(nn.Module):
    def __init__(self, x_dim=4096, y_dim=2, num_classes=16):
        super(BasicConvNet, self).__init__()
        # 特征提取器
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=409, kernel_size=3, stride=3, padding=1),
            nn.ReLU(inplace=True), 

            nn.Conv2d(in_channels=409, out_channels=409, kernel_size=3, stride=3, padding=1),
            nn.ReLU(inplace=True),
        )
        # 分类器
        self.classifier = nn.Sequential(
            nn.Conv2d(409, 128, kernel_size=3, stride=3, padding=1),nn.ReLU(True),
            nn.BatchNorm2d(128),
            nn.Flatten(1,-1),
            nn.Linear(128*152, 32),
            nn.ReLU(True),
            nn.Linear(32, 16),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
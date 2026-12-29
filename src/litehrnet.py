import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule


# SpatialWeighting 类定义
class SpatialWeighting(nn.Module):
    def __init__(self, channels, ratio=16):
        super(SpatialWeighting, self).__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // ratio, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // ratio, channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.global_avgpool(x)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        return x * out


# LiteHRNet 类定义
class LiteHRNet(nn.Module):
    def __init__(self, in_channels=3, num_branches=3, num_keypoints=21):
        super(LiteHRNet, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        # 假设有 3 个分支，每个分支不同的特征尺寸和层次
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                SpatialWeighting(32)  # 在每个分支中添加 SpatialWeighting 模块
            ) for _ in range(num_branches)
        ])

        # 分支融合
        self.fuse_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            ) for _ in range(num_branches)
        ])

        # 最终输出层，用于输出关键点热力图
        self.final_layer = nn.Conv2d(32, num_keypoints, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.stem(x)

        # 各个分支的前向传播
        branches_output = [branch(x) for branch in self.branches]

        # 融合各个分支
        fused_output = sum(
            [fuse_layer(branch_output) for fuse_layer, branch_output in zip(self.fuse_layers, branches_output)])

        # 预测关键点热力图
        out = self.final_layer(fused_output)

        return out




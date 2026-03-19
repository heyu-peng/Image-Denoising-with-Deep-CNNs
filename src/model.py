import os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.utils.data as td
import torchvision as tv
import pandas as pd
from PIL import Image
from matplotlib import pyplot as plt
from utils import imshow, NNRegressor


class DnCNN(NNRegressor):

    def __init__(self, D, C=64, in_channels=3, out_channels=1):
        super(DnCNN, self).__init__()
        self.D = D
        self.in_channels = in_channels
        self.out_channels = out_channels

        # convolution layers
        self.conv = nn.ModuleList()
        self.conv.append(nn.Conv3d(in_channels, C, 3, padding=1))
        self.conv.extend([nn.Conv3d(C, C, 3, padding=1) for _ in range(D)])
        self.conv.append(nn.Conv3d(C, out_channels, 3, padding=1))
        # apply He's initialization
        for i in range(len(self.conv[:-1])):
            nn.init.kaiming_normal_(
                self.conv[i].weight.data, nonlinearity='relu')

        # batch normalization
        self.bn = nn.ModuleList()
        self.bn.extend([nn.BatchNorm3d(C) for _ in range(D)])
        # initialize the weights of the Batch normalization layers
        for i in range(D):
            nn.init.constant_(self.bn[i].weight.data, 1.25 * np.sqrt(C))

        # adapt input to output channels if mismatch
        if in_channels != out_channels:
            self.adapter = nn.Conv3d(in_channels, out_channels, 1)
        else:
            self.adapter = None

    def forward(self, x):
        D = self.D
        h = F.relu(self.conv[0](x))
        for i in range(D):
            h = F.relu(self.bn[i](self.conv[i+1](h)))
        y = self.conv[D+1](h)
        if self.adapter is not None:
            x = self.adapter(x)
        return y + x


class UDnCNN(NNRegressor):

    def __init__(self, D, C=64, in_channels=3, out_channels=1):
        super(UDnCNN, self).__init__()
        self.D = D
        self.in_channels = in_channels
        self.out_channels = out_channels

        # convolution0 layers
        self.conv = nn.ModuleList()
        self.conv.append(nn.Conv3d(in_channels, C, 3, padding=1))
        self.conv.extend([nn.Conv3d(C, C, 3, padding=1) for _ in range(D)])
        self.conv.append(nn.Conv3d(C, out_channels, 3, padding=1))
        # apply He's initialization
        for i in range(len(self.conv[:-1])):
            nn.init.kaiming_normal_(
                self.conv[i].weight.data, nonlinearity='relu')

        # batch normalization
        self.bn = nn.ModuleList()
        self.bn.extend([nn.BatchNorm3d(C) for _ in range(D)])
        # initialize the weights of the Batch normalization layers
        for i in range(D):
            nn.init.constant_(self.bn[i].weight.data, 1.25 * np.sqrt(C))

        # adapt input to output channels if mismatch
        if in_channels != out_channels:
            self.adapter = nn.Conv3d(in_channels, out_channels, 1)
        else:
            self.adapter = None

    def forward(self, x):
        D = self.D
        h = F.relu(self.conv[0](x))
        h_buff = []
        idx_buff = []
        shape_buff = []
        for i in range(D//2-1):
            shape_buff.append(h.shape)
            h, idx = F.max_pool3d(F.relu(self.bn[i](self.conv[i+1](h))),
                                  kernel_size=(2, 2, 2), return_indices=True)
            h_buff.append(h)
            idx_buff.append(idx)
        for i in range(D//2-1, D//2+1):
            h = F.relu(self.bn[i](self.conv[i+1](h)))
        for i in range(D//2+1, D):
            j = i - (D // 2 + 1) + 1
            h = F.max_unpool3d(F.relu(self.bn[i](self.conv[i+1]((h+h_buff[-j])/np.sqrt(2)))),
                               idx_buff[-j], kernel_size=(2, 2, 2), output_size=shape_buff[-j])
        y = self.conv[D+1](h)
        if self.adapter is not None:
            x = self.adapter(x)
        return y + x


class DUDnCNN(NNRegressor):

    def __init__(self, D, C=64, in_channels=3, out_channels=1):
        super(DUDnCNN, self).__init__()
        self.D = D
        self.in_channels = in_channels
        self.out_channels = out_channels

        # compute k(max_pool) and l(max_unpool)
        k = [0]
        k.extend([i for i in range(D//2)])
        k.extend([k[-1] for _ in range(D//2, D+1)])
        l = [0 for _ in range(D//2+1)]
        l.extend([i for i in range(D+1-(D//2+1))])
        l.append(l[-1])

        # holes and dilations for convolution layers
        holes = [2**(kl[0]-kl[1])-1 for kl in zip(k, l)]
        dilations = [i+1 for i in holes]

        # convolution layers
        self.conv = nn.ModuleList()
        self.conv.append(
            nn.Conv3d(in_channels, C, 3, padding=dilations[0], dilation=dilations[0]))
        self.conv.extend([nn.Conv3d(C, C, 3, padding=dilations[i+1],
                                    dilation=dilations[i+1]) for i in range(D)])
        self.conv.append(
            nn.Conv3d(C, out_channels, 3, padding=dilations[-1], dilation=dilations[-1]))
        # apply He's initialization
        for i in range(len(self.conv[:-1])):
            nn.init.kaiming_normal_(
                self.conv[i].weight.data, nonlinearity='relu')

        # batch normalization
        self.bn = nn.ModuleList()
        self.bn.extend([nn.BatchNorm3d(C) for _ in range(D)])
        # initialize the weights of the Batch normalization layers
        for i in range(D):
            nn.init.constant_(self.bn[i].weight.data, 1.25 * np.sqrt(C))

        # adapt input to output channels if mismatch
        if in_channels != out_channels:
            self.adapter = nn.Conv3d(in_channels, out_channels, 1)
        else:
            self.adapter = None

    def forward(self, x):
        D = self.D
        h = F.relu(self.conv[0](x))
        h_buff = []

        for i in range(D//2 - 1):
            torch.backends.cudnn.benchmark = True
            h = self.conv[i+1](h)
            torch.backends.cudnn.benchmark = False
            h = F.relu(self.bn[i](h))
            h_buff.append(h)

        for i in range(D//2 - 1, D//2 + 1):
            torch.backends.cudnn.benchmark = True
            h = self.conv[i+1](h)
            torch.backends.cudnn.benchmark = False
            h = F.relu(self.bn[i](h))

        for i in range(D//2 + 1, D):
            j = i - (D//2 + 1) + 1
            torch.backends.cudnn.benchmark = True
            h = self.conv[i+1]((h + h_buff[-j]) / np.sqrt(2))
            torch.backends.cudnn.benchmark = False
            h = F.relu(self.bn[i](h))

        y = self.conv[D+1](h)
        if self.adapter is not None:
            x = self.adapter(x)
        return y + x

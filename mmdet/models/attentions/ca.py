import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmdet.utils import OptMultiConfig
from mmengine.model import BaseModule

from mmdet.registry import MODELS


class h_sigmoid(BaseModule):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(BaseModule):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


# @MODELS.register_module()
# class CA(BaseModule):
#     def __init__(self,
#                  in_channels: int,
#                  out_channels:int,
#                  reduction=32,
#                  reduce_ratio: int = 16,
#                  act_cfg:dict = dict(type='Sigmoid')
#                  ):
#         super(CA, self).__init__()
#         self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
#         self.pool_w = nn.AdaptiveAvgPool2d((1, None))
#
#         mip_channels = max(8, in_channels // reduction)
#
#         self.conv1 = ConvModule(in_channels=in_channels,
#                                 out_channels=mip_channels,
#                                 kernel_size=1,
#                                 stride=1,
#                                 padding=0)
#         # self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
#         self.bn1 = nn.BatchNorm2d(mip_channels)
#         self.act = h_swish()
#
#         # self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
#         # self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
#         self.conv_h = ConvModule(in_channels=mip_channels,
#                                  out_channels=out_channels,
#                                  kernel_size=1,
#                                  stride=1,
#                                  padding=0,
#                                  conv_cfg=None,
#                                  act_cfg=act_cfg)
#         self.conv_w = ConvModule(in_channels=mip_channels,
#                                  out_channels=out_channels,
#                                  kernel_size=1,
#                                  stride=1,
#                                  padding=0,
#                                  conv_cfg=None,
#                                  act_cfg=act_cfg)
#
#     def forward(self, x):
#         identity = x
#
#         n, c, h, w = x.size()
#         x_h = self.pool_h(x)
#         x_w = self.pool_w(x).permute(0, 1, 3, 2)
#
#         y = torch.cat([x_h, x_w], dim=2)
#         y = self.conv1(y)
#         y = self.bn1(y)
#         y = self.act(y)
#
#         x_h, x_w = torch.split(y, [h, w], dim=2)
#         x_w = x_w.permute(0, 1, 3, 2)
#
#         a_h = self.conv_h(x_h)
#         a_w = self.conv_w(x_w)
#
#         out = identity * a_w * a_h
#
#         return out
@MODELS.register_module()
class CA(BaseModule):
    def __init__(self, in_channels, reduction=32):
        super(CA, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        oup=in_channels
        mip = max(8, in_channels // reduction)

        self.conv1 = nn.Conv2d(in_channels, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_w * a_h

        return out

if __name__=='__main__':
    x=torch.randn(1,256,80,80)
    ca=CA(256,256)
    y=ca(x)
    print(y.shape)
# Copyright (c) OpenMMLab. All rights reserved.
import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmengine.model import BaseModule
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.utils import ConfigType, OptMultiConfig
from ..layers import CSPLayer
from .pagat import PAGAT


@MODELS.register_module()
class CSPNeXtGAFPN(BaseModule):
    """Path Aggregation Network with CSPNeXt blocks.

    Args:
        in_channels (Sequence[int]): Number of input channels per scale.
        out_channels (int): Number of output channels (used at each scale)
        num_csp_blocks (int): Number of bottlenecks in CSPLayer.
            Defaults to 3.
        use_depthwise (bool): Whether to use depthwise separable convolution in
            blocks. Defaults to False.
        expand_ratio (float): Ratio to adjust the number of channels of the
            hidden layer. Default: 0.5
        upsample_cfg (dict): Config dict for interpolate layer.
            Default: `dict(scale_factor=2, mode='nearest')`
        conv_cfg (dict, optional): Config dict for convolution layer.
            Default: None, which means using conv2d.
        norm_cfg (dict): Config dict for normalization layer.
            Default: dict(type='BN')
        act_cfg (dict): Config dict for activation layer.
            Default: dict(type='Swish')
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None.
    """

    def __init__(
            self,
            in_channels: Sequence[int],
            out_channels: int,
            num_csp_blocks: int = 3,
            use_depthwise: bool = False,
            expand_ratio: float = 0.5,
            upsample_cfg: ConfigType = dict(scale_factor=2, mode='nearest'),
            conv_cfg: bool = None,
            norm_cfg: ConfigType = dict(type='BN', momentum=0.03, eps=0.001),
            act_cfg: ConfigType = dict(type='Swish'),
            init_cfg: OptMultiConfig = dict(
                type='Kaiming',
                layer='Conv2d',
                a=math.sqrt(5),
                distribution='uniform',
                mode='fan_in',
                nonlinearity='leaky_relu')
    ) -> None:
        super().__init__(init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.gat = PAGAT(in_feature=in_channels[0])  # 128

        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule

        # build top-down blocks
        self.upsample = nn.Upsample(**upsample_cfg)
        self.out_convs = nn.ModuleList()
        for i in range(len(in_channels)):
            self.out_convs.append(
                conv(
                    in_channels[i],
                    out_channels,
                    3,
                    padding=1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))
        self.reduce_layer_2 = ConvModule(
            in_channels[2],
            in_channels[1],
            1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg
        )  # 512->256
        self.reduce_layer_1 = ConvModule(
            in_channels[1],
            in_channels[0],
            1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg
        )  # 256->128

        self.csp_43_0 = CSPLayer(
            in_channels=in_channels[1] * 2,
            out_channels=in_channels[1],
            num_blocks=num_csp_blocks,
            add_identity=False,
            use_depthwise=use_depthwise,
            use_cspnext_block=True,
            expand_ratio=expand_ratio,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg
        )  ######256

        self.csp_32_0 = CSPLayer(
            in_channels=in_channels[0] * 3,
            out_channels=in_channels[0],
            num_blocks=num_csp_blocks,
            add_identity=False,
            use_depthwise=use_depthwise,
            use_cspnext_block=True,
            expand_ratio=expand_ratio,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg
        )  ########128
        self.downsample_1 = conv(
            in_channels[1],
            in_channels[1],
            3,
            stride=2,
            padding=1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        self.downsample_0 = conv(
            in_channels[0],
            in_channels[0],
            3,
            stride=2,
            padding=1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
        self.csp_23_1 = CSPLayer(
            in_channels=in_channels[0] * 3,
            out_channels=in_channels[1],
            num_blocks=num_csp_blocks,
            add_identity=False,
            use_depthwise=use_depthwise,
            use_cspnext_block=True,
            expand_ratio=expand_ratio,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg
        )  # 128*3->256
        self.csp_34_1 = CSPLayer(
            in_channels=in_channels[1] * 2,
            out_channels=in_channels[2],
            num_blocks=num_csp_blocks,
            add_identity=False,
            use_depthwise=use_depthwise,
            use_cspnext_block=True,
            expand_ratio=expand_ratio,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg

        )  # 256*2->512

    def forward(self, inputs: Tuple[Tensor, ...]) -> Tuple[Tensor, ...]:
        """
        Args:
            inputs (tuple[Tensor]): input features.

        Returns:
            tuple[Tensor]: YOLOXPAFPN features.
        illustration of a minimal bifpn unit
        P4_0 -------------------------> P4_2 -------->
           |-------------|                ↑
                         ↓                |
        P3_0 ---------> P3_1 ---------> P3_2 -------->
           |-------------|--------------↑ ↑
                         |--------------↓ |
        P2_0 -----------pgat-----------> P2_2 -------->
           |-------------|--------------↑
        """

        assert len(inputs) == len(self.in_channels)

        p2_0 = inputs[0]  # 128,80,80
        p3_0 = inputs[1]  # 256,40,40
        p4_0 = inputs[2]  # 512,20,20

        # p4_0,p3_0->p3_1
        feat_4 = p4_0  # 512,20,20
        feat_3 = p3_0  # 256,40,40
        feat_4 = self.reduce_layer_2(feat_4)  # 512->256 ->256,20,20
        upsample_feat_4 = self.upsample(feat_4)  # 256,40,40
        p3_1 = self.csp_43_0(torch.cat([upsample_feat_4, feat_3], 1))  # 256,40,40

        #####ADD
        p2_gat = self.gat(p2_0)  # 128

        # p2_2=p2_0+p3_1
        feat_2 = p2_0  # 128,80,80
        feat_2_gat = p2_gat  # 128,80,80
        feat_3_1 = p3_1  # 256,40,40
        feat_3_1 = self.reduce_layer_1(feat_3_1)  # 128,40,40
        upsample_feat_3_1 = self.upsample(feat_3_1)  # 128,80,80
        p2_2 = self.csp_32_0(torch.cat([upsample_feat_3_1, feat_2, feat_2_gat], 1))  # 128,80,80

        # p3_2=p2_2+p3_0+p3_1
        feat_2_2 = p2_2  # 128,80,80
        feat_3_0 = p3_0  # 256,40,40
        feat_3_1 = p3_1  # 256,40,40
        feat_3_0 = self.reduce_layer_1(feat_3_0)  # 128,40,40
        feat_3_1 = self.reduce_layer_1(feat_3_1)  # 128,40,40
        feat_2_2 = self.downsample_0(feat_2_2)  # 128,40,40
        p3_2 = self.csp_23_1(torch.cat([feat_3_0, feat_3_1, feat_2_2], 1))  # 256,40,40

        # p4_2=p4_0+p3_2
        feat3_2 = p3_2  # 256,40,40
        feat4_0 = p4_0  # 512,20,20
        feat3_2 = self.downsample_1(feat3_2)  # 256,20,20
        feat4_0 = self.reduce_layer_2(feat4_0)  # 256,20,20
        p4_2 = self.csp_34_1(torch.cat([feat3_2, feat4_0], 1))

        outs = [p2_2, p3_2, p4_2]

        for idx, conv in enumerate(self.out_convs):
            outs[idx] = conv(outs[idx])

        return tuple(outs)

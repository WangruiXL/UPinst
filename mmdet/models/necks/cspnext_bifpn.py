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


@MODELS.register_module()
class CSPNeXtBiFPN(BaseModule):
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
                nonlinearity='leaky_relu'),
            # dsgats=(None, None, dict(type='DSGAT',))
    ) -> None:
        super().__init__(init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels

        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule

        # build top-down blocks
        self.upsample = nn.Upsample(**upsample_cfg)
        self.reduce_layers = nn.ModuleList()
        self.top_down_blocks = nn.ModuleList()
        # for idx in range(len(in_channels) - 1, 0, -1):  # range(2start, 0stop, -1step)
        #     self.reduce_layers.append(
        #         ConvModule(
        #             in_channels[idx],
        #             in_channels[idx - 1],
        #             1,
        #             conv_cfg=conv_cfg,
        #             norm_cfg=norm_cfg,
        #             act_cfg=act_cfg))
        #     self.top_down_blocks.append(
        #         CSPLayer(
        #             in_channels[idx - 1] * 2,
        #             in_channels[idx - 1],
        #             num_blocks=num_csp_blocks,
        #             add_identity=False,
        #             use_depthwise=use_depthwise,
        #             use_cspnext_block=True,
        #             expand_ratio=expand_ratio,
        #             conv_cfg=conv_cfg,
        #             norm_cfg=norm_cfg,
        #             act_cfg=act_cfg))

        # # build bottom-up blocks
        # self.downsamples = nn.ModuleList()
        # self.bottom_up_blocks = nn.ModuleList()
        # for idx in range(len(in_channels) - 1):
        #     self.downsamples.append(
        #         conv(
        #             in_channels[idx],
        #             in_channels[idx],
        #             3,
        #             stride=2,
        #             padding=1,
        #             conv_cfg=conv_cfg,
        #             norm_cfg=norm_cfg,
        #             act_cfg=act_cfg))
        #     self.bottom_up_blocks.append(
        #         CSPLayer(
        #             in_channels[idx] * 2,
        #             in_channels[idx + 1],
        #             num_blocks=num_csp_blocks,
        #             add_identity=False,
        #             use_depthwise=use_depthwise,
        #             use_cspnext_block=True,
        #             expand_ratio=expand_ratio,
        #             conv_cfg=conv_cfg,
        #             norm_cfg=norm_cfg,
        #             act_cfg=act_cfg))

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
            in_channels=in_channels[0] * 2,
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
        # self.downsample_2 = conv(
        #     in_channels[2],
        #     in_channels[2],
        #     3,
        #     stride=2,
        #     padding=1,
        #     conv_cfg=conv_cfg,
        #     norm_cfg=norm_cfg,
        #     act_cfg=act_cfg)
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
        P2_0 -------------------------> P2_2 -------->
        """

        assert len(inputs) == len(self.in_channels)
        # print(len(inputs))  3 p2,p3,p4
        # for i in range(0,3):
        #     print(inputs[i].shape)
        '''
        0 torch.Size([4, 128, 80, 80])p2
        1 torch.Size([4, 256, 40, 40])p3
        2 torch.Size([4, 512, 20, 20])p4
'''

        p2_0 = inputs[0]  # 128,80,80
        p3_0 = inputs[1]  # 256,40,40
        p4_0 = inputs[2]  # 512,20,20

        # p4_0,p3_0->p3_1
        feat_4 = p4_0  # 512,20,20
        feat_3 = p3_0  # 256,40,40
        feat_4 = self.reduce_layer_2(feat_4)  # 512->256 ->256,20,20
        upsample_feat_4 = self.upsample(feat_4)  # 256,40,40
        p3_1 = self.csp_43_0(torch.cat([upsample_feat_4, feat_3], 1))  # 256,40,40

        # p2_2=p2_0+p3_1
        feat_2 = p2_0  # 128,80,80
        feat_3_1 = p3_1  # 256,40,40
        feat_3_1 = self.reduce_layer_1(feat_3_1)  # 128,80,80
        upsample_feat_3_1 = self.upsample(feat_3_1)  # 128,80,80
        p2_2 = self.csp_32_0(torch.cat([upsample_feat_3_1, feat_2], 1))  # 128,80,80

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
        # outs.append(p2_2)
        # outs.append(p3_2)
        # outs.append(p4_2)

        #         # top-down path
        #         inner_outs = [inputs[-1]]
        #         # print(inputs[-1].shape)torch.Size([4, 512, 20, 20])p4
        #
        #         for idx in range(len(self.in_channels) - 1, 0, -1):  # 2,0,-1 ->idx=2,1
        #             feat_heigh = inner_outs[0]
        #             feat_low = inputs[idx - 1]
        #             feat_heigh = self.reduce_layers[len(self.in_channels) - 1 - idx](
        #                 feat_heigh)
        #             print(f'feat_height:{feat_heigh.shape}')
        #             '''4,256,20,20'''
        #             inner_outs[0] = feat_heigh
        #
        #             upsample_feat = self.upsample(feat_heigh)
        #             print(f'upsample_feat:{upsample_feat.shape}')
        #             '''4,256,40,40'''
        #
        #             inner_out = self.top_down_blocks[len(self.in_channels) - 1 - idx](
        #                 torch.cat([upsample_feat, feat_low], 1))
        #             print(f'*****inner_out:{inner_out.shape}')
        #             '''*****[4, 256, 40, 40]
        #             inner_out.shape
        #                        2
        #                        torch.Size([4, 256, 40, 40])
        #                        1
        #                        torch.Size([4, 128, 80, 80])
        #            '''
        #             inner_outs.insert(0, inner_out)
        #
        #         for i in range(len(inner_outs)):
        #             print(i)
        #             inner_i = inner_outs[i]
        #             print(f'inner_i:{inner_i.shape}')
        #             '''
        #             0:4,128,80,80
        #             1:4,128,40,40,
        #             2,4,256,20,20'''
        #
        #         # bottom-up path
        #         outs = [inner_outs[0]]  # 256
        #         print(f'inner_outs[0]:{inner_outs[0].shape}')
        #         '''4,128,80,80'''
        #         for idx in range(len(self.in_channels) - 1):  # 0.1
        #             feat_low = outs[-1]
        #             print(f'feat_low:{feat_low.shape}')
        #             '''4,128,80,80'''
        #             feat_height = inner_outs[idx + 1]  # 128
        #             '''4,128,40,40'''
        #             print(f'feat_height:{feat_height.shape}')
        #             downsample_feat = self.downsamples[idx](feat_low)
        #             print(f'downsample_feat:{downsample_feat.shape}')
        #             '''4,128,40,40'''
        #             out = self.bottom_up_blocks[idx](
        #                 torch.cat([downsample_feat, feat_height], 1))
        #             outs.append(out)
        #         for i in range(len(outs)):
        #             print(i)
        #             print(f'out_i:{outs[i].shape}')
        #         '''0
        # out_i:torch.Size([4, 128, 80, 80])
        # 1
        # out_i:torch.Size([4, 256, 40, 40])
        # 2
        # out_i:torch.Size([4, 512, 20, 20])
        # '''

        # out convs
        for idx, conv in enumerate(self.out_convs):
            outs[idx] = conv(outs[idx])

        return tuple(outs)

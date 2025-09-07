import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from mmdet.registry import MODELS
from warnings import warn
from mmcv.ops import SimpleRoIAlign
from torch.nn.modules.utils import _pair

# from mmdet.models.builder import HEADS, build_loss
from mmcv.cnn import ConvModule, build_upsample_layer
# from .fcn_mask_head import BYTES_PER_FLOAT, GPU_MEM_LIMIT, _do_paste_mask


def adj_index(h, k, node_num):
    dist = torch.cdist(h, h, p=2)
    each_adj_index = torch.topk(dist, k, dim=2).indices
    adj = torch.zeros(
        h.size(0), node_num, node_num,
        dtype=torch.int, device=h.device, requires_grad=False
    ).scatter_(dim=2, index=each_adj_index, value=1)
    return adj


class GraphAttentionLayer(nn.Module):
    """
    Simple GAT layer, similar to https://arxiv.org/abs/1710.10903
    """

    def __init__(self, in_features, out_features, alpha=0.2, concat=True):
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat

        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))

        self.activation = nn.ELU()
        self.leakyrelu = nn.LeakyReLU(self.alpha)
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

    def forward(self, h, adj):
        Wh = torch.matmul(h, self.W)
        e = self._prepare_attentional_mechanism_input(Wh)
        attention = torch.where(adj > 0, e, -9e15 * torch.ones_like(e))
        attention = F.softmax(attention, dim=2)
        h_prime = torch.matmul(attention, Wh)

        if self.concat:
            return self.activation(h_prime)
        else:
            return h_prime

    def _prepare_attentional_mechanism_input(self, Wh):
        Wh1 = torch.matmul(Wh, self.a[:self.out_features, :])
        Wh2 = torch.matmul(Wh, self.a[self.out_features:, :])
        e = Wh1 + Wh2.transpose(1, 2)
        return self.leakyrelu(e)

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'

@MODELS.register_module()
class PAGAT(nn.Module):
    def __init__(self, in_feature,
                 top_k=11, token=3, alpha=0.2, num_heads=1):
        """Dense version of GAT."""
        super(PAGAT, self).__init__()
        out_feature=in_feature
        self.top_k = top_k
        hidden_feature = in_feature
        self.conv = ConvModule(in_feature, hidden_feature, token, stride=token)
        self.attentions = [
            GraphAttentionLayer(
                hidden_feature, hidden_feature, alpha=alpha, concat=True
            ) for _ in range(num_heads)
        ]

        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

        self.out_att = GraphAttentionLayer(
            hidden_feature * num_heads, out_feature, alpha=alpha, concat=False)

        self.deconv = build_upsample_layer(
            cfg=dict(type='deconv',
                     in_channels=out_feature, out_channels=out_feature,
                     kernel_size=token, stride=token)
        )
        self.activation = nn.ELU()
        self._init_weights()

    def _init_weights(self):
        for m in [self.deconv]:
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        h = self.conv(x)
        batch_size, in_feature, column, row = h.shape  # h (N,C,H,W)
        node_num = column * row
        h = h.view(
            batch_size, in_feature, node_num).permute(0, 2, 1)  # h (N,H*W,in_feature)
        adj = adj_index(h, self.top_k, node_num)

        h = torch.cat([att(h, adj) for att in self.attentions], dim=2)

        h = self.activation(self.out_att(h, adj))

        h = h.view(batch_size, column, row, -1).permute(0, 3, 1, 2)
        h = F.interpolate(
            self.deconv(h), x.shape[-2:], mode='bilinear', align_corners=True)
        return F.relu(h + x)

import torch
import torch.nn as nn
from torch.autograd import Variable as V

import cv2
import numpy as np
from mmdet.registry import MODELS
from .utils import weight_reduce_loss


def dice_loss(pred,
              target,
              weight=None,
              eps=1e-3,
              reduction='mean',
              naive_dice=False,
              avg_factor=None):
    smooth = 0.0
    input = pred.flatten(1)
    target = target.flatten(1).float()

    a = torch.sum(input * target, 1)
    if naive_dice:
        b = torch.sum(input, 1)
        c = torch.sum(target, 1)
        d = (2 * a + eps) / (b + c + eps)
    else:
        b = torch.sum(input * input, 1) + eps
        c = torch.sum(target * target, 1) + eps
        d = (2 * a + smooth) / (b + c + smooth)

    loss = 1 - d
    if weight is not None:
        assert weight.ndim == loss.ndim
        assert len(weight) == len(pred)
    loss = weight_reduce_loss(loss, weight, reduction, avg_factor)
    return loss


@MODELS.register_module()
class dice_bce_loss(nn.Module):
    def __init__(self,
                 use_sigmoid=True,
                 activate=True,
                 reduction='mean',
                 naive_dice=True,
                 loss_weight=1.0,
                 eps=1e-3
                 ):
        super(dice_bce_loss, self).__init__()
        self.use_sigmoid = use_sigmoid
        self.reduction = reduction
        self.naive_dice = naive_dice
        self.loss_weight = loss_weight
        self.eps = eps
        self.activate = activate
        self.bce_loss = nn.BCELoss()

    # def soft_dice_coeff(self, y_pred, y_true):
    #     smooth = 0.0  # may change
    #     if self.batch:
    #         i = torch.sum(y_true)
    #         j = torch.sum(y_pred)
    #         intersection = torch.sum(y_true * y_pred)
    #     else:
    #         i = y_true.sum(1).sum(1).sum(1)
    #         j = y_pred.sum(1).sum(1).sum(1)
    #         intersection = (y_true * y_pred).sum(1).sum(1).sum(1)
    #     score = (2. * intersection + smooth) / (i + j + smooth)
    #     # score = (intersection + smooth) / (i + j - intersection + smooth)#iou
    #     return score.mean()
    #
    # def soft_dice_loss(self, y_pred, y_true):
    #     loss = 1 - self.soft_dice_coeff(y_true, y_pred)
    #     return loss

    def forward(self,
                pred,
                target,
                weight=None,
                reduction_override=None,
                avg_factor=None
                ):
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)

        if self.activate:
            if self.use_sigmoid:
                pred = pred.sigmoid()
            else:
                raise NotImplementedError
        bce_input = pred.flatten(1)
        bce_target = target.flatten(1).float()
        loss_a = self.bce_loss(bce_input,
                               bce_target
                               )
        loss_b = self.loss_weight *dice_loss(
            pred,
            target,
            weight,
            eps=self.eps,
            reduction=reduction,
            naive_dice=self.naive_dice,
            avg_factor=avg_factor
                           )
        return loss_a + loss_b

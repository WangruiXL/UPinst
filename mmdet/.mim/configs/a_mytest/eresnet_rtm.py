_base_ = '../rtmdet/rtmdet-ins_s_8xb32-300e_coco.py'

# custom_imports = dict(imports=['mmcls.models'], allow_failed_imports=False)
# custom_imports = dict(imports=['mmseg.models'], allow_failed_imports=False)
model = dict(
    backbone=dict(
        _delete_=True,
        # init_cfg=dict(type='Pretrained', checkpoint=checkpoint),
        type='EResNet',
    ),
    neck=dict(
        # in_channels=[128, 320, 512],
        in_channels=[256],
        out_channels=128, num_csp_blocks=1),
    bbox_head=dict(in_channels=128, feat_channels=128))

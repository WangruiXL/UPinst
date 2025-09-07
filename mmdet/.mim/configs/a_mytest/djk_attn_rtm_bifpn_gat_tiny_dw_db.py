_base_='../rtmdet/rtmdet_tiny_8xb32-300e_coco.py'
model=dict(
    backbone=dict(
        type='CSPNeXt_attn',
        # deepen_factor=0.167,
        # widen_factor=0.375,
        # use_depthwise=True
    ),
    neck=dict(
        type='CSPNeXtGAFPN',
        # use_depthwise=True
        # in_channels=[128, 256, 512],
        # out_channels=128,
        # num_csp_blocks=1,
        # expand_ratio=0.5,
        # norm_cfg=dict(type='SyncBN'),
        # act_cfg=dict(type='SiLU', inplace=True)
    )
)
_base_='../rtmdet/rtmdet-ins_s_8xb32-300e_coco.py'
model=dict(
    backbone=dict(
            channel_attention=False
    ),
    neck=dict(
        type='CSPNeXtGAFPN',
        in_channels=[128, 256, 512],
        out_channels=128,
        num_csp_blocks=1,
        expand_ratio=0.5,
        norm_cfg=dict(type='SyncBN'),
        act_cfg=dict(type='SiLU', inplace=True)
    )
)
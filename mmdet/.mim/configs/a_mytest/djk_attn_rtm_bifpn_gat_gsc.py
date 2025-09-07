_base_='../rtmdet/rtmdet_s_djk.py'
model=dict(
    backbone=dict(
        type='CSPNeXt_attn',
        # use_depthwise=True
    ),
    neck=dict(
        type='CSPNeXtGAFPN',
        in_channels=[128, 256, 512],
        use_depthwise=True,
        out_channels=128,
        num_csp_blocks=1,
        expand_ratio=0.5,
        norm_cfg=dict(type='SyncBN'),
        act_cfg=dict(type='SiLU', inplace=True)
    )
)
_base_='../rtmdet/rtmdet_s_djk.py'
model=dict(
    backbone=dict(
        channel_attention=False,
        # type='CSPNeXt_attn',
        # use_depthwise=True
    ),
    neck=dict(
        type='CSPNeXtBiFPN',
        in_channels=[128, 256, 512],
        out_channels=128,
        num_csp_blocks=1,
        expand_ratio=0.5,
        norm_cfg=dict(type='SyncBN'),
        act_cfg=dict(type='SiLU', inplace=True),
        # use_depthwise=True
    )
)
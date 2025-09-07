_base_='../rtmdet/rtmdet_s_djk.py'
model=dict(
    neck=dict(
        type='CSPNeXtGAFPN_2',
        in_channels=[128, 256, 512],
        out_channels=128,
        num_csp_blocks=1,
        expand_ratio=0.5,
        norm_cfg=dict(type='SyncBN'),
        act_cfg=dict(type='SiLU', inplace=True)
    )
)
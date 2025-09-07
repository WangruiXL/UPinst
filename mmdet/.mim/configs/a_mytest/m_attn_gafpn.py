_base_='../rtmdet/rtmdet-ins_m_8xb32-300e_coco.py'
model=dict(
    backbone=dict(
        type='CSPNeXt_attn'
    ),
    neck=dict(
        type='CSPNeXtGAFPN',
        in_channels=[192, 384, 768],
        out_channels=192,
        num_csp_blocks=2,
        expand_ratio=0.5,
        norm_cfg=dict(type='SyncBN'),
        act_cfg=dict(type='SiLU', inplace=True)
    )
)
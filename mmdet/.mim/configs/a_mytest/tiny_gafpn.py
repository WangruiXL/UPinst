_base_='../rtmdet/rtmdet-ins_tiny_8xb32-300e_coco.py'
model=dict(
    # backbone=dict(
    #     type='CSPNeXt_attn',
    #     deepen_factor=0.167,
    #     widen_factor=0.375,
    # ),
    neck=dict(
        type='CSPNeXtGAFPN',
        # in_channels=[96, 192, 384],
        # out_channels=96,
        # num_csp_blocks=1,
        # expand_ratio=0.5,
        norm_cfg=dict(type='SyncBN'),
        act_cfg=dict(type='SiLU', inplace=True)
    )
)
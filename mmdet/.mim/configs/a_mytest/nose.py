_base_='../rtmdet/rtmdet-ins_s_8xb32-300e_coco.py'
model=dict(
    backbone=dict(
            channel_attention=False
    ),
)
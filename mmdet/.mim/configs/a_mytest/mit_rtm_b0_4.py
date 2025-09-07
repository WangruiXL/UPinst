_base_='../rtmdet/rtmdet-ins_s_8xb32-300e_coco.py'
# checkpoint = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/mit_b0_20220624-7e0fe6dd.pth'  # b0
# checkpoint = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/mit_b1_20220624-02e5a6a1.pth'  # b1
# checkpoint = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/mit_b2_20220624-66e8bf70.pth'  # b2
# checkpoint = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/mit_b3_20220624-13b1141c.pth'  # b3
# checkpoint = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/mit_b4_20220624-d588d980.pth'  # b4
# checkpoint = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/mit_b5_20220624-658746d9.pth'  # b5

# custom_imports = dict(imports=['mmcls.models'], allow_failed_imports=False)
custom_imports = dict(imports=['mmseg.models'], allow_failed_imports=False)
model = dict(
    backbone=dict(
        _delete_=True,
        # init_cfg=dict(type='Pretrained', checkpoint=checkpoint),
        type='mmseg.MixVisionTransformer',
        in_channels=3,
        embed_dims=32,
        # embed_dims=64,
        num_stages=4,
        # num_heads=[1, 2, 5, 8],
        # num_layers=[3, 4, 6, 3],
        num_layers=[2, 2, 2, 2],
        num_heads=[1, 2, 5, 8],
        patch_sizes=[7, 3, 3, 3],
        sr_ratios=[8, 4, 2, 1],
        out_indices=(0,1, 2, 3),
        mlp_ratio=4,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,

    ),
    neck=dict(
        _delete_=True,
        type='FPN',
        #in_channels=[128, 320, 512],
        # num_csp_blocks=1
        in_channels=[32,64, 160, 256],
        out_channels=128,
        start_level=1,
        add_extra_convs='on_output',  # use P5
        num_outs=5,
        relu_before_extra_convs=True),
    bbox_head=dict(in_channels=128, feat_channels=128))
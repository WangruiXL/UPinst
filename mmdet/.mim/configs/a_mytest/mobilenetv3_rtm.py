_base_='../rtmdet/rtmdet-ins_s_8xb32-300e_coco.py'
custom_imports = dict(imports=['mmcls.models'], allow_failed_imports=False)

model = dict(
    backbone=dict(
        _delete_=True,  # 将 _base_ 中关于 backbone 的字段删除
        type='mmcls.MobileNetV3',  # 使用 mmcls 中的 MobileNetV3
        arch='small',
        out_indices=(3, 8, 11),  # 修改 out_indices
        # init_cfg=dict(
        #     type='Pretrained',
        #     checkpoint=checkpoint_file,
        #     prefix='backbone.')),  # MMCls 中主干网络的预训练权重含义 prefix='backbone.'，为了正常加载权重，需要把这个 prefix 去掉。
),
    neck=dict(in_channels=[24, 48, 96], out_channels=128, num_csp_blocks=1),
    bbox_head=dict(in_channels=128, feat_channels=128))

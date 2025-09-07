_base_='../rtmdet/rtmdet-ins_s_8xb32-300e_coco.py'

# custom_imports = dict(imports=['mmcls.models'], allow_failed_imports=False)
# custom_imports = dict(imports=['mmseg.models'], allow_failed_imports=False)
model = dict(
    backbone=dict(
        _delete_=True,
        type='EfficientNet',
        arch='b0',
        out_indices=(6,4,3 ),

    ),
    neck=dict(in_channels=[40, 112, 1280], out_channels=128, num_csp_blocks=1),
    bbox_head=dict(in_channels=128, feat_channels=128))
# DWPose skeleton transfer

The 50 fixed pairs combine synthetic Syn-Vis portraits with pose maps derived from 39 Shisei mannequins and 11 VITON-HD photos. DWPose extracts body, hand and face landmarks on CPU and renders them at resolution 512. [Portrait and pose sources and licenses](../pose_photo_transfer/)

```sh
python3 -m evaluation.pose_skeleton_transfer.evaluate --model klein_refcontrol_pose
```

The Judge receives the skeleton, identity reference and generated result in that order. Archived run M002069-edit-02 scored 50 outputs and averaged **3.04/5 (0.608)**. [ImgEdit Judge](../imgedit/)

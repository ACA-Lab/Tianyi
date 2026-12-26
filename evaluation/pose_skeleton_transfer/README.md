# DWPose skeleton transfer

The 50 fixed pairs combine synthetic Syn-Vis portraits with pose maps derived from 39 Shisei mannequins and 11 VITON-HD photos. DWPose extracts body, hand and face landmarks on CPU and renders them at resolution 512. [Portrait and pose sources and licenses](../pose_photo_transfer/)

```sh
python3 -m evaluation.pose_skeleton_transfer.evaluate --model klein_refcontrol_pose
```

The Judge receives the skeleton, identity reference and generated result in that order. Archived run M002069-edit-02 scored 50 outputs and averaged **3.04/5 (0.608)**. [ImgEdit Judge](../imgedit/)

## MetaX C500

Use the [RefControl setup](../../tianyi/platforms/MUXI_C500/klein_refcontrol_pose/README.md)
and a directory shared by the preparation and inference hosts. Run preparation
once on CPU, or reuse the A100 inputs as described below. The preparation
step downloads the [source images](../pose_photo_transfer/),
[YOLOX](https://huggingface.co/fashn-ai/DWPose) and
[DWPose](https://huggingface.co/hr16/DWPose-TorchScript-BatchSize5).

```sh
python3 -m evaluation.pose_skeleton_transfer.evaluate_MUXIC500 \
  --model klein_refcontrol_pose --phase prepare --output-dir /shared/pose50
```

DWPose landmarks can vary across CPUs. All 50 maps matched the benchmark on
an AMD EPYC 7742. To reuse the A100 maps, copy only the inputs so each platform
keeps its own results.

```sh
mkdir -p /shared/pose50
cp -R outputs/klein_refcontrol_pose/pose_skeleton_transfer50/inputs /shared/pose50/
```

Run the full evaluation on C500 with the prepared inputs. The loader checks
each portrait, source photograph and skeleton against the benchmark before
generation. ImgEdit Judge scores the skeleton, portrait and result in that order.

```sh
python3 -m evaluation.pose_skeleton_transfer.evaluate_MUXIC500 \
  --model klein_refcontrol_pose --output-dir /shared/pose50
```

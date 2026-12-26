# FLUX.2 Klein RefControl Pose on MetaX C500

RefControl transfers the pose of a skeleton to a person in a portrait. Pass
the skeleton first and the portrait second. The [A100 pipeline](../../../models/klein_refcontrol_pose/infer.py)
resizes both to 512 × 768 and runs the BF16 model with CPU offload, 50 steps,
guidance 4 and LoRA scale 1.

## Inference

Set `MUXI_RENDER_DEVICE` for the [shared C500 image](../whitebox_cartoonizer/README.md).
Request access to [FLUX.2 Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)
and export `HF_TOKEN`. The runner downloads the base and the
[RefControl adapter](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-pose-lora)
from Hugging Face.

Example inputs · [skeleton.png](../../../models/klein_refcontrol_pose/skeleton.png) · [portrait.jpg](../../../models/klein_refcontrol_pose/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/klein_refcontrol_pose/run.sh \
  --image /workspace/tianyi/models/klein_refcontrol_pose/skeleton.png \
          /workspace/tianyi/models/klein_refcontrol_pose/portrait.jpg \
  --prompt 'apply pose from image 1 with reference from image 2' \
  --seed 42 --output /outputs/klein_refcontrol_pose/result.png
```

## Evaluation

Follow the [skeleton transfer setup](../../../../evaluation/pose_skeleton_transfer/README.md#metax-c500)
to prepare the 50 pairs on CPU. Use the same skeleton maps on both platforms.
The evaluator generates one portrait per pair with seeds 42–91 and scores it
with ImgEdit Judge.

```sh
python3 -m evaluation.pose_skeleton_transfer.evaluate_MUXIC500 --model klein_refcontrol_pose --output-dir /shared/pose50
```

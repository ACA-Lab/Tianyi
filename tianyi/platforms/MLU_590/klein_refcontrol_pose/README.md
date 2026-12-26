# FLUX.2 Klein RefControl Pose

RefControl Pose applies the pose in a skeleton map to the subject in a
portrait. Both RGB references are resized to 512 × 768. The BF16 FLUX.2
Klein Base 9B model uses the pose LoRA at weight 1, 50 sampling steps,
guidance 4, and a CPU seed. Model CPU offload keeps inactive weights in
host memory.

The launcher downloads the pinned adapter and base from Hugging Face.
Accept the base model terms and authenticate before the first run.
[Base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)
· [Pose LoRA](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-pose-lora/tree/e562c72fff89579fab70b05b03669dd51dbd2ff1)

Pass the skeleton first.

Example inputs · [skeleton.png](../../../models/klein_refcontrol_pose/skeleton.png) · [portrait.jpg](../../../models/klein_refcontrol_pose/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/klein_refcontrol_pose/run.sh \
  --image /workspace/tianyi/models/klein_refcontrol_pose/skeleton.png \
          /workspace/tianyi/models/klein_refcontrol_pose/portrait.jpg \
  --seed 42 \
  --prompt 'apply pose from image 1 with reference from image 2' \
  --output /outputs/result.png
```

The evaluator downloads the original 50 image pairs, builds the skeleton
maps with DWPose on CPU, and runs ImgEdit Judge on the results.
[Dataset and scoring](../../../../evaluation/pose_skeleton_transfer/README.md)

```sh
python3 evaluation/pose_skeleton_transfer/evaluate_MLU590.py --model klein_refcontrol_pose
```

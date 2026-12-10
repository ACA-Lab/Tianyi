# FLUX.2 Klein RefControl Pose

Example inputs · [portrait.jpg](portrait.jpg) · [skeleton.png](skeleton.png)

```sh
tianyi/models/klein_refcontrol_pose/run.sh --image /workspace/tianyi/models/klein_refcontrol_pose/skeleton.png /workspace/tianyi/models/klein_refcontrol_pose/portrait.jpg \
  --prompt "apply pose from image 1 with reference from image 2" --output /outputs/result.png
```

The skeleton supplies the pose and the portrait supplies identity. Both are resized to 512 × 768. The BF16 adapter runs on one A100 with model CPU offload. [Adapter](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-9B-reference-pose-lora) · [Gated base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)

See the [50-pair evaluation](../../../evaluation/pose_skeleton_transfer/).

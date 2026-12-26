# AnyPose

AnyPose transfers the pose from the second photograph to the person in the first. The recorded pipeline runs the Qwen-Image-Edit-2511 BF16 transformer on two A100 40 GB GPUs and places the text encoder and VAE on device 0. Both pose LoRAs use scale 0.7. The Lightning adapter uses scale 1.0, four denoising steps and true CFG 1.0. The launcher uses GPUs 0 and 1 by default. [Author weights and instructions](https://huggingface.co/lilylilith/AnyPose/tree/27c4b1f7688940d39767e652fe8d87faf44a0881) · [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [Lightning](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/tree/d74eba145674fd7e31b949324e148e21e7118abd)

Example inputs · [portrait.jpg](portrait.jpg) · [dancer-pose-source.jpg](dancer-pose-source.jpg)

```sh
GPU_ID=0,1 bash tianyi/models/anypose/run.sh \
  --image /workspace/tianyi/models/anypose/portrait.jpg \
          /workspace/tianyi/models/anypose/dancer-pose-source.jpg \
  --prompt 'Match the pose in the second image.' \
  --seed 42 --output /outputs/result.png
```

Run the 50 frozen edits and their assessments from the repository root.

## Evaluation

```bash
python3 -m evaluation.pose_photo_transfer.evaluate --model anypose
```

M001143 completed all 50 pairs in `M001143-edit-04`. The raw Judge mean was **3.33/5**, or **0.666** after normalization. The recorded task rubric scores visible pose and identity correspondence, naturalness and detail. It supplies the same task description for each pair and does not repeat the generation prompt. [Dataset and scoring](../../../evaluation/pose_photo_transfer/README.md)

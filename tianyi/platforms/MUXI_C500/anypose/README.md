# AnyPose on MetaX C500

[AnyPose](https://huggingface.co/lilylilith/AnyPose) transfers the pose
in the second photograph to the person in the first. The shared
[A100 loader](../../../models/anypose/infer.py) downloads
[Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511),
both AnyPose adapters and [Lightning](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning).
The adapter scales are 0.7, 0.7 and 1.0. The BF16 transformer runs on two
cards with four denoising steps and true CFG 1.0.

## Inference

Use the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` and `MUXI_SECOND_RENDER_DEVICE` to the two assigned
render nodes. Put the [A100 lookup table](../pyramid_flow_sd3/README.md#inference) in `outputs/`.

Example inputs · [portrait.jpg](../../../models/anypose/portrait.jpg) · [dancer-pose-source.jpg](../../../models/anypose/dancer-pose-source.jpg)

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/anypose/run.sh \
  --image /workspace/tianyi/models/anypose/portrait.jpg \
          /workspace/tianyi/models/anypose/dancer-pose-source.jpg \
  --prompt 'Match the pose in the second image.' \
  --seed 42 --output /outputs/anypose.png
```

## Evaluation

Keep the same environment. The [pose transfer benchmark](../../../../evaluation/pose_photo_transfer/README.md)
uses its own fixed instruction for all 50 pairs. The normalized Judge
score was **0.662** on C500 and **0.666** on A100.

```sh
python3 -m evaluation.pose_photo_transfer.evaluate_MUXIC500 --model anypose
```

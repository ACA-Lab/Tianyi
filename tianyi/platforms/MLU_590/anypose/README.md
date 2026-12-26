# AnyPose on MLU590

[AnyPose](https://huggingface.co/lilylilith/AnyPose/tree/27c4b1f7688940d39767e652fe8d87faf44a0881) transfers the pose from a second photograph to the person in the first. It runs Qwen-Image-Edit-2511 in BF16 with two pose LoRAs at 0.7 each and the four-step Lightning adapter at 1.0.

## Inference

Keep the portrait first. Cards 0 and 1 share the transformer blocks. Set `MLU_CARD` and `MLU_CARD2` to select another pair.

Example inputs · [portrait.jpg](../../../models/anypose/portrait.jpg) · [dancer-pose-source.jpg](../../../models/anypose/dancer-pose-source.jpg)

```bash
tianyi/platforms/MLU_590/anypose/run.sh \
  --image /workspace/tianyi/models/anypose/portrait.jpg \
          /workspace/tianyi/models/anypose/dancer-pose-source.jpg \
  --prompt 'Match the pose in the second image.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

The [50-pair evaluation](../../../../evaluation/pose_photo_transfer/README.md) uses a [fixed instruction](../../../models/anypose/pose.json) and seeds 42–91. ImgEdit Judge receives the portrait, pose reference and edited image in that order.

```bash
python3 evaluation/pose_photo_transfer/evaluate_MLU590.py --model anypose
```

The mean Judge score was 3.33/5 (0.666 normalized) on both MLU590 and A100.

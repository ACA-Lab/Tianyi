# LTX-2.3 Relight on Ascend 910B

Use a 33-frame, 1280 × 704 clip with a light-direction ball in the upper right. The runner downloads the [Relight adapter](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Relight) and [base weights](../../../models/ltx23_relight/config.json).

```sh
bash tianyi/platforms/Ascend_910B/ltx23_relight/run.sh --video /outputs/room.mp4 \
  --prompt 'relight the video to match the light-direction ball. hard directional sunlight from the right' \
  --output /outputs/relit.mp4
```

The [evaluation](../../../../evaluation/davis_relight/) downloads [DAVIS 2017](https://davischallenge.org/davis2017/code.html) and reports PSNR and SSIM on five clips.

```sh
python3 -m evaluation.davis_relight.evaluate_ascend910b --model ltx23_relight
```

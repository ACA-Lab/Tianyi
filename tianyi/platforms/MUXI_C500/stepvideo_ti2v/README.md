# StepVideo TI2V on MetaX C500

StepVideo animates a reference image from a text prompt. Its VAE encodes
the image on the last of four cards. The four cards share the BF16
transformer and pass the final latents back to the VAE for decoding.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICES` to four comma-separated render nodes on one host.
The first run downloads
the [StepVideo weights](https://huggingface.co/stepfun-ai/stepvideo-ti2v/tree/3d7471a88c57ddc1387b2eae46cd003dafbc8c5b).

Example input · [reference.jpg](../../../models/stepvideo_ti2v/reference.jpg)

```sh
bash tianyi/platforms/MUXI_C500/stepvideo_ti2v/run.sh \
  --image /workspace/tianyi/models/stepvideo_ti2v/reference.jpg \
  --prompt 'The subject turns toward the camera.' \
  --seed 42 --output /outputs/video.mp4
```

The [A100 sampling settings](../../../models/stepvideo_ti2v/config.json)
use 50 steps, guidance 9, time shift 13 and motion score 5. The author’s
video processor crops the 992 × 544 canvas to 960 × 540 and writes
102 frames at 25 fps.

## Evaluation

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) scores 15 videos
on CPU using the same image and prompt pairs and seeds 42–56 as A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model stepvideo_ti2v
```

# SEINE on MLU590

[SEINE](https://github.com/Vchitect/SEINE) animates a still image from a text
prompt. The first frame conditions the other 15 frames. The FP16 sampler runs
250 DDPM steps with guidance 8 and saves a 560 × 240 video at 8 fps.

The first run downloads [SEINE](https://huggingface.co/Vchitect/SEINE)
and [Stable Diffusion 1.4](https://huggingface.co/CompVis/stable-diffusion-v1-4).

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Example input · [bear.jpg](../../../models/seine/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/seine/run.sh \
  --image /workspace/tianyi/models/seine/bear.jpg \
  --prompt 'A bear walks through shallow water' \
  --seed 42 --output /outputs/generated.mp4
```

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) downloads the 15
image and prompt pairs, generates one clip per pair and scores ten dimensions.
Results go to `outputs/seine/vbench-i2v15-mlu590/vbench_metrics.json`.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model seine
```

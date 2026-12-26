# LTX-2 Squish on MLU590

[Squish](https://huggingface.co/ovi054/LTX-2-19b-Squish-LoRA) animates a squeeze effect from a still image. The [A100 workflow](../../../models/ltx2_squish/workflow.json) applies the distilled LoRA at 0.5 to both the denoiser and the text projection, then applies Squish at 1.0. The MLU adapter moves FP8 conversion and the sampler’s scalar logit to CPU. The diffusion model runs on one MLU590.

## Inference

Build the [shared image](../../../../dockerfiles/README.md#mlu590-images). The runner downloads [four files](../../../models/ltx2_squish/config.json) from Hugging Face. Euler ancestral CFG++ uses eight steps and CFG 4 to generate 65 frames at 512 × 512 and 24 fps.

Example input · [bear.jpg](../../../models/ltx2_squish/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltx2_squish/run.sh \
  --image /workspace/tianyi/models/ltx2_squish/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx2_squish/sample.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx2_squish
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) downloads 15 image and prompt pairs, generates one clip per pair with seeds 42–56, and reports the mean over ten dimensions. Results go to `outputs/ltx2_squish/vbench-i2v15-mlu590/`.

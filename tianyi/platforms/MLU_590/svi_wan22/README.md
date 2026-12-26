# Stable Video Infinity 2.0 on MLU590

[SVI 2.0](https://github.com/vita-epfl/Stable-Video-Infinity/tree/bab066229ea530a09587bed52c41ed6089bd509f) animates a still image with [Wan2.2 I2V A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B). The two [LoRAs](https://huggingface.co/epfl-vita/svi-model/tree/f9bdd50c57e4c28f0d088b6bad8afa3fdc3bc1ac/version-2.0) guide the high- and low-noise stages. Each request uses the same image for the first frame and the reference anchor.

## Inference

The first run downloads the weights from Hugging Face.

Example input · [source.jpg](../../../models/svi_wan22/source.jpg)

```bash
bash tianyi/platforms/MLU_590/svi_wan22/run.sh \
  --image /workspace/tianyi/models/svi_wan22/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/svi.mp4
```

One MLU590 runs 50 BF16 denoising steps at CFG 5. The CPU holds inactive weights and computes the double-precision positional embeddings. The output is an 81-frame clip at 832 × 480 and 15 fps.

## VBench I2V

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model svi_wan22
```

The evaluator generates one clip for each of 15 image–prompt pairs using seeds 42–56. It averages the ten dimension scores and writes the results to `outputs/svi_wan22/vbench-i2v15-mlu590/`.

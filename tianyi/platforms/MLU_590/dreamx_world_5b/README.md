# DreamX-World-5B on MLU590

[DreamX-World-5B](https://github.com/AMAP-ML/DreamX-World) animates a still image from a prompt and a camera path. This entry uses the causal pipeline with the forward camera action (`wk`, speed 6). Four denoising steps per block produce 33 frames at 1280 × 704 and 16 fps.

## Inference

The [shared recipe](../../../models/dreamx_world_5b/config.json) downloads the DreamX checkpoint from Hugging Face and the Wan 2.2 text encoder, tokenizer and VAE from ModelScope. Run `python3 -m scripts.build_mlu590_sincos` once on an A100 with the same `HF_HOME` to cache the tables used to reproduce the noise sequence.

Example input · [bear.jpg](../../../models/dreamx_world_5b/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/dreamx_world_5b/run.sh \
  --image /workspace/tianyi/models/dreamx_world_5b/bear.jpg \
  --prompt 'A bear stands in shallow water' \
  --seed 42 --output /outputs/dreamx.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model dreamx_world_5b
```

The MLU generates one video for each of the 15 [VBench I2V](../../../../evaluation/vbench_i2v/README.md) image and prompt pairs. The CPU scorer reports the mean across ten dimensions.

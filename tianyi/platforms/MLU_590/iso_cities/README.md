# isoCities on MLU590

[isoCities](https://huggingface.co/Astroboy/isoCities/tree/f8ad7c4fc44acce2e1385924db3d7f5a5a2ca5b7)
is a Stable Diffusion 1.5 fine-tune for isometric city illustrations.
The author recommends describing the scene as an isometric city.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/iso_cities/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/iso_cities/run.sh \
    --prompt 'an illustration of an isometric city, digital art, highly detailed, canals and bridges' \
    --seed 42 --output /outputs/canals.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model iso_cities
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.

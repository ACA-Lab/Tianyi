# StyleGAN2 OmniArt on MLU590

This StyleGAN2 checkpoint generates artwork from Gaussian latents. On MLU590, the sampler uses constant synthesis noise and mixed precision in the high-resolution blocks.

## Inference

The command samples one image under `outputs/omniart/`. Use `--count` to change the number of images.

```sh
tianyi/platforms/MLU_590/stylegan2_omniart/run.sh \
  --seed 42 --output-dir /outputs/omniart
```

## Evaluation

The evaluator scores 100 generated images against the fixed National Gallery of Art reference set. FID and KID are written to `outputs/stylegan2_omniart/nga-omniart-mlu590/metrics.json`.

```sh
python3 evaluation/nga_omniart/evaluate_MLU590.py --model stylegan2_omniart
```

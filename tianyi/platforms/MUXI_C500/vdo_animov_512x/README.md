# VDO Animov 512x on MetaX C500

[VDO Animov 512x](https://huggingface.co/vdo/animov-512x/tree/b2b82ae626394cb326ad461d540a7dee4d116f6b)
is a ModelScope text-to-video model fine-tuned for anime clips. The script
downloads the Diffusers checkpoint on first use. C500 runs CLIP with eager
attention to preserve its causal mask. The text encoder, U-Net and VAE all
use FP16.

## Generate a clip

Set `MUXI_RENDER_DEVICE` to the allocated card's render node and run from
the repository root. Include `anime` in a custom prompt as the model card
requests.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/vdo_animov_512x/run.sh \
  --prompt "anime, a red fox walking along a mountain lake at sunrise" \
  --seed 42 --output /outputs/fox.mp4
```

The clip in `outputs/fox.mp4` has eight 448 × 256 frames at 8 fps.
The [A100 settings](../../../models/vdo_animov_512x/config.json) use
16 DDIM steps, guidance 7.5 and the negative prompt `blurry, deformed, static`.

## Evaluate on VBench

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model vdo_animov_512x
```

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) uses
the 15 original prompts without adding a style prefix. It generates one
clip per prompt with seeds 42–56 and averages the 16 dimension scores.

# Kipaki Egyptian Sci-Fi on MetaX C500

[Kipaki](https://huggingface.co/Conflictx/Kipaki-EgyptianSciFi/tree/c33c93ff0405ad4b502a1abf89e4033f09420a95)
adds an Egyptian sci-fi style token to
[Stable Diffusion 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1).
The [A100 settings](../../../models/kipaki_egyptian_scifi/config.json)
use FP16 weights, four DDIM steps and guidance 7.5 at 512 × 512.
C500 uses eager CLIP attention and rounds selected UNet convolution
outputs to FP16 before adding the bias.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card’s render node. The
launcher downloads the base model and the embedding. Include `Kipaki`
in the prompt to activate the style.

```sh
bash tianyi/platforms/MUXI_C500/kipaki_egyptian_scifi/run.sh \
  --prompt 'a small castle on a hill, Kipaki, detailed illustration' \
  --seed 42 --output /outputs/castle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
official prompts and device seeds 42–141. None of these prompts contains
`Kipaki`, so the score measures object generation with the style inactive.
Both platforms scored 0.10625.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kipaki_egyptian_scifi
```

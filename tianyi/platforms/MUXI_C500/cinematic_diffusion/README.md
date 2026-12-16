# Cinematic Diffusion on MetaX C500

[Cinematic Diffusion](https://huggingface.co/ckpt/Cinematic-Diffusion) generates cinematic stills
from text. C500 uses the [A100 configuration](../../../models/cinematic_diffusion/config.json)
for 512 × 512 images with FP16 weights, 20 PNDM steps and guidance 7.5.
The launcher enables MACA's A100-compatible random number generator.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the allocated card. The first run downloads the weights
from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/cinematic_diffusion/run.sh \
  --prompt "a yellow taxi on a rainy street at night" --seed 42 --output /outputs/scene.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for each
of the first 100 prompts with seeds 42–141. The CPU detector scores single-object
and two-object prompts separately and averages the two success rates.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cinematic_diffusion
```

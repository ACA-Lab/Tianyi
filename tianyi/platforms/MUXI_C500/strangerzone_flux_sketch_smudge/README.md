# FLUX Sketch Smudge LoRA on MetaX C500

[Sketch Smudge](https://huggingface.co/strangerzonehf/Flux-Sketch-Smudge-LoRA)
adds soft shading and pencil strokes to images from FLUX.1-dev. C500 uses
the [A100 settings](../../../models/strangerzone_flux_sketch_smudge/config.json)
for 1024 × 1024 images, with 28 FlowMatch Euler steps and guidance 3.5.
The text encoders and transformer run in FP16 and the VAE decodes in FP32.

## Inference

Run from the repository root with the [shared C500 image](../whitebox_cartoonizer/README.md).
The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Include `Sketch Smudge` in
your prompt to apply the sketch style.

```sh
bash tianyi/platforms/MUXI_C500/strangerzone_flux_sketch_smudge/run.sh \
  --prompt 'Sketch Smudge, a wooden bench under a willow tree' \
  --seed 42 --output /outputs/strangerzone_flux_sketch_smudge/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged, with CPU seeds 42 to 141. The C500 generates one image per
prompt. GenEval scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_sketch_smudge
```

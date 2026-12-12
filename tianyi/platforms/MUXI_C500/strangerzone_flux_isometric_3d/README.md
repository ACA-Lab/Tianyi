# FLUX Isometric 3D LoRA on MetaX C500

[Isometric 3D](https://huggingface.co/strangerzonehf/Flux-Isometric-3D-LoRA)
adds an isometric illustration style to
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
C500 uses the [A100 settings](../../../models/strangerzone_flux_isometric_3d/config.json)
for 1024 × 1024 images, 28 FlowMatch Euler steps and guidance 3.5.
The pipeline loads in FP16 and decodes with an FP32 VAE.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the allocated card's render node.
The launcher downloads the base model from ModelScope and the LoRA from
Hugging Face. Start the prompt with `Isometric 3D` to activate the style.

```sh
bash tianyi/platforms/MUXI_C500/strangerzone_flux_isometric_3d/run.sh \
  --prompt 'Isometric 3D, a park bench under a maple tree' --seed 42 \
  --output /outputs/strangerzone_flux_isometric_3d/bench.png
```

## Evaluation

Both platforms use the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
unchanged, with CPU seeds 42 to 141. The C500 evaluator runs on CPU and
averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_isometric_3d
```

# XLabs FLUX ControlNet Canny on MetaX C500

[XLabs Canny](https://huggingface.co/XLabs-AI/flux-controlnet-canny)
guides FLUX.1-dev with edges extracted from a reference photo. The prompt
describes what to draw and the edges preserve the layout of the scene.

## Inference

Follow the [C500 setup](../README.md#setup) and copy the shared
[A100 noise table](../pyramid_flow_sd3/README.md#inference) to
`outputs/a100-trig.npz`.
The runner downloads the base model from ModelScope and the ControlNet
weights from Hugging Face.

Example input · [bench.jpg](../../../models/xlabs_flux_controlnet_canny/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/xlabs_flux_controlnet_canny/run.sh \
  --image /workspace/tianyi/models/xlabs_flux_controlnet_canny/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

The [A100 configuration](../../../models/xlabs_flux_controlnet_canny/config.json)
uses 12 steps, guidance 4, true guidance 3 and control weight 0.8.
The sampler runs in BF16 with CPU offload and writes a 512 × 512 image.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) pairs the first
100 prompts with COCO validation photos and uses seeds 42–141.
The CPU scorer averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_controlnet_canny
```

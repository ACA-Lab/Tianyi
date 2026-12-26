# XLabs FLUX Realism LoRA on MetaX C500

[XLabs Realism](https://huggingface.co/XLabs-AI/flux-RealismLora) is a rank-16
LoRA for photographic images. The native XLabs sampler runs FLUX.1-dev in
BF16 at 1024 × 768 with 50 steps and guidance 4. The decoder uses FP32.

## Inference

Follow the [C500 setup](../README.md#setup) and place the shared
[A100 noise table](../pyramid_flow_sd3/README.md#inference) in
`outputs/a100-trig.npz`. The first run downloads the LoRA and T5 from
Hugging Face and the FLUX.1-dev and CLIP weights from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/xlabs_flux_realism_lora/run.sh \
  --prompt 'a portrait in soft afternoon light' --seed 42 --output /outputs/realism.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#xlabs-flux-realism-on-c500)
runs the first 100 prompts with seeds 42–141. The evaluator averages the
single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_realism_lora
```

# ERNIE-Image Q4_K_M on MetaX C500

[ERNIE-Image Q4_K_M](https://huggingface.co/unsloth/ERNIE-Image-GGUF/tree/7b6dfaae7389b463d7fb4669e33c560d36ad108c)
generates 1024 × 1024 images from short descriptions. The first run downloads
the quantized model and the [prompt enhancer, text encoder and VAE](https://huggingface.co/Comfy-Org/ERNIE-Image/tree/82fe29a5cd056f8b1deebc50570f125bcd4f4bea).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned card. The
[A100 workflow](../../../models/ernie_image_q4_k_m/workflow.json) uses seed 0
for prompt expansion. On C500 the enhancer runs on CPU and the denoiser uses
BF16, 50 Euler steps, the simple schedule and guidance 4.

```sh
bash tianyi/platforms/MUXI_C500/ernie_image_q4_k_m/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts
with image seeds 42–141. Both platforms passed 79 of 80 single-object prompts
and 16 of 20 two-object prompts, for a mean category accuracy of **0.89375**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ernie_image_q4_k_m
```

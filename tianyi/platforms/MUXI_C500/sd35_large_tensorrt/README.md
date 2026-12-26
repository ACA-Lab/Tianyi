# Stable Diffusion 3.5 Large TensorRT export on MetaX C500

SD 3.5 Large generates 1024 × 1024 images from text. C500 runs the two
CLIP encoders in PyTorch and executes the exported T5, transformer and VAE
graphs in BF16. Only one stage occupies the card at a time.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. Accept the Hugging
Face terms for [SD 3.5 Large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large)
and its [TensorRT export](https://huggingface.co/stabilityai/stable-diffusion-3.5-large-tensorrt).
Set `HF_TOKEN` for the first download.

```sh
bash tianyi/platforms/MUXI_C500/sd35_large_tensorrt/run.sh \
  --prompt "A photo of a bench" --seed 42 --output /outputs/bench.png
```

The [A100 configuration](../../../models/sd35_large_tensorrt/config.json)
selects 30 FlowMatch Euler steps, guidance 3.5 and an empty negative prompt.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores 100 prompts with
seeds 42–141. Mean category accuracy was **0.94375** on C500 and **0.92500**
on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_large_tensorrt
```

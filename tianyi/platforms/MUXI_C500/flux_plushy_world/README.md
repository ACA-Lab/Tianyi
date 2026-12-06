# Plushy World FLUX on MetaX C500

Plushy World is a LoRA for generating images in a plush-toy style with FLUX.1-dev. The C500 launcher shares the A100 pipeline and uses BF16 with model CPU offload. Both platforms use 512 × 512 output, 20 FlowMatch Euler steps, guidance 3.5, and a 256-token text limit. C500 uses MACA's A100-compatible CUDA generator. [Published adapter](https://huggingface.co/alvdansen/plushy-world-flux/tree/1c55f0319860d5ee982c34a79834fc3dc7ac02be)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the adapter and base weights. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/flux_plushy_world/run.sh \
  --prompt '3dcndylnd style, a plush rabbit sitting on a bench' \
  --seed 42 --output /outputs/rabbit.png
```

## Evaluation

Both platforms use the 100 GenEval prompts as published. Mean category accuracy was **0.83125** on C500 and **0.8375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_plushy_world
```

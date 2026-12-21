# Nitro-E on MetaX C500

AMD's distilled Nitro-E generates 512 × 512 images in four FlowMatch Euler steps. Both platforms use BF16, guidance 0, the author's caption cleaning and a GPU generator. C500 loads the VAE directly on the card through Accelerate. The first run downloads the pinned model and its two dependencies. [Checkpoint](https://huggingface.co/amd/Nitro-E/tree/3ad0c9fd2087ac6f99f26db5318837aa1c7fe385) · [Llama text encoder](https://modelscope.cn/models/LLM-Research/Llama-3.2-1B) · [DC-AE](https://modelscope.cn/models/mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/nitro_e/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

Keep the C500 available for both image generation and GenEval scoring.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nitro_e
```

C500 scored **0.850** and A100 scored **0.875** on the same 100 GenEval prompts. [GenEval dataset and scoring](../../../../evaluation/geneval/README.md)

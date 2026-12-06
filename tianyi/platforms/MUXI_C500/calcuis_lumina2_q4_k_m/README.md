# calcuis Lumina-Image 2.0 Q4_K_M on MetaX C500

Lumina-Image 2.0 generates images from text. This GGUF release uses a Q4_K_M denoiser and a Gemma 2 2B text encoder. C500 uses the A100 ComfyUI workflow at 1024 × 1024 with 25 `res_multistep` steps, the `simple` schedule and CFG 4. The first run downloads the [checkpoint, encoder and VAE](https://huggingface.co/calcuis/lumina-gguf/tree/7e594eee76ffffdcc7240c81eb9686b73751481a).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/calcuis_lumina2_q4_k_m/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model calcuis_lumina2_q4_k_m
```

[GenEval100](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds 42–141 as the A100 evaluation. The accepted C500 run scored **0.725**, and A100 scored **0.7625**.

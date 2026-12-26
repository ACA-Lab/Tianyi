# QuantStack FLUX.1 Krea dev Q4_K_M on MetaX C500

FLUX.1 Krea dev generates images from text. C500 uses the A100 ComfyUI workflow at 1024 × 1024 with 28 Euler steps, the `simple` schedule, CFG 1 and FLUX guidance 3.5. Disabling dynamic VRAM keeps the memory manager used in the accepted C500 run.

The first run downloads the [Q4_K_M checkpoint](https://huggingface.co/QuantStack/FLUX.1-Krea-dev-GGUF/tree/b17b5df266ee23dcdea70e027173002aac36a1c8), [CLIP and T5 encoders](https://huggingface.co/comfyanonymous/flux_text_encoders/tree/6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5) and the [FLUX.1 VAE](https://modelscope.cn/models/AI-ModelScope/FLUX.1-dev/files).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/quantstack_flux_1_krea_q4_k_m/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model quantstack_flux_1_krea_q4_k_m
```

[GenEval100](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds 42–141 as the A100 evaluation. The accepted C500 run scored **0.94375**, and A100 scored **0.925**.

# City96 HiDream-I1 Fast Q4_K_M on MetaX C500

HiDream-I1 Fast generates images from text with a four-encoder conditioning stack. C500 uses the A100 ComfyUI workflow with BF16 sampling, 16 Euler steps, the simple schedule and CFG 1 at 1024 × 1024. The first run downloads the pinned [Q4_K_M checkpoint](https://huggingface.co/city96/HiDream-I1-Fast-gguf/tree/35b44ecb8a958abfa3f6b17f28d8a094f133eb57) and [encoders and VAE](https://huggingface.co/calcuis/hidream-gguf/tree/236df9d1b6b1de1b5340853636650e30bed4c059).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/hidream_i1_fast_q4_k_m/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hidream_i1_fast_q4_k_m
```

[GenEval100](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds 42–141 as the A100 evaluation. The accepted C500 run scored **1.000**.

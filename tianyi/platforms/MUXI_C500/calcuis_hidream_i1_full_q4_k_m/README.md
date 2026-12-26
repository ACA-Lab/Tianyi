# calcuis HiDream-I1 Full Q4_K_M on MetaX C500

This GGUF release of HiDream-I1 Full generates images from text using four text encoders. C500 uses the A100 ComfyUI workflow at 1024 × 1024 with 25 Euler steps, the beta schedule and CFG 5. The first run downloads the pinned [Q4_K_M checkpoint, encoders and VAE](https://huggingface.co/calcuis/hidream-gguf/tree/236df9d1b6b1de1b5340853636650e30bed4c059).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/calcuis_hidream_i1_full_q4_k_m/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model calcuis_hidream_i1_full_q4_k_m
```

[GenEval100](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds 42–141 as the A100 evaluation. The accepted C500 run scored **0.975**.

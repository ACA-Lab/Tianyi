# DALL-E 3 XL v2 LoRA on MetaX C500

DALL-E 3 XL v2 is a text-to-image LoRA for Fluently XL v2. The runner downloads the pinned base and adapter and applies the LoRA at scale 0.8. Both platforms use FP16, 768 × 768 images, 24 Euler steps, CFG 5, and CUDA seeds. [Fluently XL v2 weights](https://huggingface.co/fluently/Fluently-XL-v2/tree/44224fb05a9c7d346c4cf2fffe3d79a569256736) · [DALL-E 3 XL v2 LoRA](https://huggingface.co/ehristoforu/dalle-3-xl-v2/tree/34e6b1b7b8327ffd89930f9ec7ae5beb92b3d4d4)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dalle_3_xl_v2/run.sh \
  --prompt "A wooden boat beside a quiet stone bridge at sunrise" \
  --seed 42 --output /outputs/dalle-3-xl-v2.png
```

## Evaluation

The evaluator scores object presence and counts using the 100 GenEval prompts. C500 scored **0.82500** and A100 scored **0.84375**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dalle_3_xl_v2
```

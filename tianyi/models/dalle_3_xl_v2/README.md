# DALL-E 3 XL v2 LoRA

Generate an image on one A100.

```sh
bash tianyi/models/dalle_3_xl_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/dalle_3_xl_v2/bench.png
```

The run applied `dalle-3-xl-lora-v2.safetensors` at scale 0.8 to the Fluently XL v2 checkpoint. It generated 768 × 768 images in FP16 using 24 Euler steps, guidance 5, the frozen negative prompt and a CUDA random generator. [Published adapter](https://huggingface.co/ehristoforu/dalle-3-xl-v2/tree/34e6b1b7b8327ffd89930f9ec7ae5beb92b3d4d4) · [Fluently XL v2](https://huggingface.co/fluently/Fluently-XL-v2/tree/44224fb05a9c7d346c4cf2fffe3d79a569256736) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model dalle_3_xl_v2
```

The archived two-worker run assigned 50 prompts to each GPU. The detector marked 79/80 single-object and 14/20 two-object images correct. The mean category accuracy is **0.84375**. [GenEval protocol](../../../evaluation/geneval/README.md)

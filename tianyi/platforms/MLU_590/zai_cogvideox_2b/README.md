# Zai CogVideoX-2B on MLU590

CogVideoX-2B generates 49 frames at 720 × 480 and 8 fps. It runs in FP16 on one MLU590 with VAE slicing and tiling, using 50 DDIM steps, guidance 6, and a seeded MLU generator. [Hugging Face](https://huggingface.co/zai-org/CogVideoX-2b/tree/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01) · [Configuration](../../../models/zai_cogvideox_2b/config.json)

```sh
bash tianyi/platforms/MLU_590/zai_cogvideox_2b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/zai_cogvideox_2b/sample.mp4
```

The 15-clip VBench run scored **0.708074** on MLU590 and **0.698472** on A100, averaged across 16 dimensions.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model zai_cogvideox_2b
```

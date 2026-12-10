# Zai CogVideoX-5B on MLU590

CogVideoX-5B generates 49 frames at 720 × 480 and 8 fps using 50 DDIM steps and guidance 6. It runs in BF16 with model CPU offload and VAE tiling. Rotary tables are computed on CPU and transferred to the MLU. [Hugging Face](https://huggingface.co/zai-org/CogVideoX-5b/tree/8fc5b281006c82b82d34fd2543d2f0ebb4e7e321) · [Configuration](../../../models/zai_cogvideox_5b/config.json)

```sh
bash tianyi/platforms/MLU_590/zai_cogvideox_5b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/zai_cogvideox_5b/sample.mp4
```

The 15-clip VBench run scored **0.655168** on MLU590 and **0.638841** on A100, averaged across 16 dimensions.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model zai_cogvideox_5b
```

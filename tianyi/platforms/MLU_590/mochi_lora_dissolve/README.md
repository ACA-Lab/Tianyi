# Mochi Dissolve LoRA on MLU590

Dissolve is a text-to-video LoRA for Mochi 1 Preview. The runner downloads the BF16 base from ModelScope and the LoRA from Hugging Face. It loads the adapter at scale 1 on one MLU590 and generates 37 frames at 848 × 480 and 8 FPS using 64 steps and guidance 6. [LoRA](https://huggingface.co/sayakpaul/mochi-lora-dissolve/tree/6ea7c38956f59da98bd5e451ca9889ee00328543) · [Base checkpoint](https://modelscope.cn/models/genmo/mochi-1-preview)

```sh
bash tianyi/platforms/MLU_590/mochi_lora_dissolve/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/mochi_lora_dissolve/swimmer.mp4
```

The 15-prompt VBench T2V run scored **0.643825** on MLU590 and **0.675083** on A100, averaged over all 16 dimensions. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model mochi_lora_dissolve
```

# HunyuanVideo-tuxemons

The A100 run used a bfloat16 HunyuanVideo transformer, a float16 pipeline and a seeded CPU generator. The adapter applies `Style of snomexut,` to each prompt and loads the LoRA at strength 1.2. It generates 33 frames at 768 × 768 and 15 fps using 30 denoising steps. [Adapter weights](https://huggingface.co/a-r-r-o-w/HunyuanVideo-tuxemons/tree/e61e5eae8ce135e203d102287691299bffa0d381) · [Base model](https://huggingface.co/hunyuanvideo-community/HunyuanVideo/tree/e8c2aaa66fe3742a32c11a6766aecbf07c56e773)

Generate a video and run the 15-video VBench evaluation from the repository root.

```bash
bash tianyi/models/hunyuanvideo_tuxemons/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/hunyuanvideo_tuxemons/sample.mp4
python3 evaluation/vbench_t2v/evaluate.py --model hunyuanvideo_tuxemons
```

The archived mean of the 16 official VBench dimensions is **0.586066**. [Sampling configuration](config.json)

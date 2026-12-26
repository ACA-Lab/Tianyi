# Xinsir SDXL Tile ControlNet

Generate a 1024 × 1024 image from a prompt and reference image on one A100. Place the input image under the checkout's `outputs` directory.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/xinsir_tile_sdxl/run.sh --image /workspace/tianyi/models/xinsir_tile_sdxl/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/xinsir_tile_sdxl/bench.png
```

The reference is resized to a 512-pixel square, reduced to 256 × 256 using BOX resampling and enlarged to 512 × 512 using bicubic resampling. The FP16 pipeline used 20 Euler steps, guidance 6.5, conditioning scale 0.8 and a CPU random generator. [ControlNet](https://huggingface.co/xinsir/controlnet-tile-sdxl-1.0/tree/1ae8d9529efe58f7362a987363ff86a7904dc84f) · [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38) · [Sampling parameters](config.json)

Run the full conditioned GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model xinsir_tile_sdxl
```

The 100 fixed prompts use COCO val2014 source photographs: 93 original images and seven two-object composites with recorded crop coordinates. The archived detector marked 58/80 single-object and 7/20 two-object images correct, for a mean category accuracy of **0.5375**. [COCO references](../../../evaluation/geneval/coco_val2014.jsonl) · [GenEval protocol](../../../evaluation/geneval/README.md)

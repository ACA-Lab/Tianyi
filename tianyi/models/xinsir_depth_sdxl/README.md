# Xinsir SDXL Depth ControlNet

Generate a 1024 × 1024 image from a prompt and reference image on one A100. Place the input image under the checkout's `outputs` directory.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/xinsir_depth_sdxl/run.sh --image /workspace/tianyi/models/xinsir_depth_sdxl/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/xinsir_depth_sdxl/bench.png
```

DPT Hybrid MiDaS estimates depth in FP32 on CUDA. Its prediction is resized to 512 × 512 with bicubic interpolation, normalized to 0–255 per image, and repeated across RGB channels. [Depth estimator](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03) The FP16 pipeline used 20 Euler steps, guidance 6.5, conditioning scale 0.8 and a CPU random generator. [ControlNet](https://huggingface.co/xinsir/controlnet-depth-sdxl-1.0/tree/961552fa2913e3aa82cdfb32cb51bf182d95207c) · [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38) · [Sampling parameters](config.json)

Run the full conditioned GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model xinsir_depth_sdxl
```

The 100 fixed prompts use COCO val2014 source photographs: 93 original images and seven two-object composites with recorded crop coordinates. The archived detector marked 72/80 single-object and 10/20 two-object images correct, for a mean category accuracy of **0.7**. [COCO references](../../../evaluation/geneval/coco_val2014.jsonl) · [GenEval protocol](../../../evaluation/geneval/README.md)

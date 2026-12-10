# SDXL T2I-Adapter MiDaS Depth

Generate a 1024 × 1024 image from a prompt and a reference image on one A100. Place the reference under the checkout's `outputs` directory.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/t2i_adapter_midas_sdxl/run.sh --image /workspace/tianyi/models/t2i_adapter_midas_sdxl/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/t2i_adapter_midas_sdxl/bench.png
```

MiDaS DPT Hybrid produces a 512 × 512 depth map from the RGB reference. The float32 depth prediction is bicubically interpolated and normalized per image. [Depth estimator](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03)

The FP16 adapter and SDXL base use 20 Euler steps, guidance 5.0, adapter scale 0.8 and conditioning factor 1.0. The original run used a CUDA random generator. [Adapter](https://huggingface.co/TencentARC/t2i-adapter-depth-midas-sdxl-1.0/tree/c3307da33f4e7f0f9b30a92c3161c75897cff190) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the full conditioned GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model t2i_adapter_midas_sdxl
```

The 100 fixed prompts use 93 original COCO images and seven two-object composites. The archived detector marked 67/80 single-object and 9/20 two-object images correct, for a mean category accuracy of **0.64375**. [Reference photographs and crop coordinates](../../../evaluation/geneval/coco_val2014.jsonl) · [GenEval protocol](../../../evaluation/geneval/README.md)

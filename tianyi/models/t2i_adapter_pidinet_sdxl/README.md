# SDXL T2I-Adapter PiDiNet Sketch

Generate a 1024 × 1024 image from a prompt and a reference image on one A100. Place the reference under the checkout's `outputs` directory.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/t2i_adapter_pidinet_sdxl/run.sh --image /workspace/tianyi/models/t2i_adapter_pidinet_sdxl/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/t2i_adapter_pidinet_sdxl/bench.png
```

PiDiNet extracts white edges on black from the RGB reference with filtering enabled. The detector and output resolutions are both 1024, preserving the aspect ratio until the SDXL pipeline resizes the condition. [Edge detector weights](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)

The FP16 adapter and SDXL base use 20 Euler steps, guidance 5.0, adapter scale 0.8 and conditioning factor 1.0. The original run used a CPU random generator. [Adapter](https://huggingface.co/TencentARC/t2i-adapter-sketch-sdxl-1.0/tree/cc3c4e3362296c6825c370b83838306723ece983) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the full conditioned GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model t2i_adapter_pidinet_sdxl
```

The 100 fixed prompts use 93 original COCO images and seven two-object composites. The archived detector marked 62/80 single-object and 10/20 two-object images correct, for a mean category accuracy of **0.6375**. [Reference photographs and crop coordinates](../../../evaluation/geneval/coco_val2014.jsonl) · [GenEval protocol](../../../evaluation/geneval/README.md)

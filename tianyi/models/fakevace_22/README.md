# FakeVace2.2

Generate an 81-frame video at 832 × 480 and 16 fps from a text prompt. The archived text-to-video graph used WanVaceToVideo with its optional reference image omitted. It ran the native high- and low-noise FP16 models for 20 Euler steps each, with a simple schedule, shift 5 and guidance scale 5. Three A100s were visible in the recorded run. [Model release](https://huggingface.co/CCP6/FakeVace2.2/tree/3e81b34645e875af8a98e4a878e53560e38c7908) · [ComfyUI](https://github.com/Comfy-Org/ComfyUI/tree/93810483a4739a1588236919a3128d3070244146)

```sh
GPU_ID=0,1,2 bash tianyi/models/fakevace_22/run.sh --prompt 'a car driving down a road' --seed 42 --output /outputs/sample.mp4
```

The high/low checkpoints come from the model release. The UMT5 encoder and Wan VAE come from the public Comfy-Org Wan-2.1 snapshot and match the archived file digests. [Component release](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

All 15 archived videos decoded. The mean across 16 VBench dimensions was **0.682957**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
GPU_ID=0,1,2 python3 evaluation/vbench_t2v/evaluate.py --model fakevace_22
```

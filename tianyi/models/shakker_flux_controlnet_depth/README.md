# Shakker Labs FLUX.1-dev Depth ControlNet

Generate a 512 × 512 image from an RGB photograph and a prompt on one A100. Put the photograph under the checkout's `outputs` directory.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/shakker_flux_controlnet_depth/run.sh --image /workspace/tianyi/models/shakker_flux_controlnet_depth/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_controlnet_depth/bench.png
```

DPT Hybrid MiDaS estimates depth in float32. The BF16 FLUX.1-dev pipeline uses model CPU offload, 20 steps, guidance 3.5, conditioning scale 0.5 and a CUDA noise generator. [ControlNet weights](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Depth/tree/2fdfbcf28432e544b41151b1064a1666fd0d5b47) · [Depth estimator](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03) · [Sampling settings](config.json)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_controlnet_depth
```

The 100 fixed prompts use 93 class-matched COCO photographs and seven two-object composites. The archived detector accepted 73/80 single-object and 15/20 two-object images, yielding mean category accuracy **0.83125**. The author's training description uses Depth Anything V2. This evaluation used DPT Hybrid MiDaS. [Reference images and crop coordinates](../../../evaluation/geneval/coco_val2014.jsonl) · [GenEval protocol](../../../evaluation/geneval/README.md)

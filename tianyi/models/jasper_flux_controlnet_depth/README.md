# Jasper AI FLUX.1-dev Depth ControlNet

Generate a 512 × 512 image from an RGB photograph and a prompt on one A100. Put the photograph under the checkout's `outputs` directory.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/jasper_flux_controlnet_depth/run.sh --image /workspace/tianyi/models/jasper_flux_controlnet_depth/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/jasper_flux_controlnet_depth/bench.png
```

DPT Hybrid MiDaS estimates depth in float32. The BF16 FLUX.1-dev pipeline uses model CPU offload, 20 steps, guidance 3.5, conditioning scale 0.6 and a CUDA noise generator. [ControlNet weights](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Depth/tree/b23eefe9b09316b0f9e287a79479fae30889cff6) · [Depth estimator](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03) · [Sampling settings](config.json)

```sh
python3 evaluation/geneval/evaluate.py --model jasper_flux_controlnet_depth
```

The 100 fixed prompts use 93 class-matched COCO photographs and seven two-object composites. The archived detector accepted 73/80 single-object and 14/20 two-object images, yielding mean category accuracy **0.80625**. The two 50-image inference ledgers and all output files were verified. The launcher exited before recording each worker's exit code. [Reference images and crop coordinates](../../../evaluation/geneval/coco_val2014.jsonl) · [GenEval protocol](../../../evaluation/geneval/README.md)

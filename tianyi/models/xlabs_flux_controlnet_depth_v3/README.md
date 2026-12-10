# XLabs FLUX ControlNet Depth v3

Generate an image from a photograph and a prompt on one A100. Place the input photograph under the checkout's `outputs` directory.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/xlabs_flux_controlnet_depth_v3/run.sh --image /workspace/tianyi/models/xlabs_flux_controlnet_depth_v3/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/xlabs_flux_controlnet_depth_v3/bench.png
```

DPT Hybrid estimates depth from the RGB photograph. The float32 prediction is bicubically resized to 512 × 512 and normalized to 8-bit depth per photograph. [Depth estimator](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03)

The FLUX.1-dev backbone uses BF16 and CPU offload. The archived run used 12 denoising steps, guidance 4, true guidance 3, ControlNet weight 0.8 and an empty negative prompt. Each seed initializes the CUDA noise generator. [ControlNet weights](https://huggingface.co/XLabs-AI/flux-controlnet-depth-v3/tree/d946476a271141641dd66159711a91c154317c70) · [XLabs inference code](https://github.com/XLabs-AI/x-flux/tree/47495425dbed499be1e8e5a6e52628b07349cba2) · [Sampling settings](config.json)

```sh
python3 evaluation/geneval/evaluate.py --model xlabs_flux_controlnet_depth_v3
```

The 100 fixed GenEval prompts use 93 original COCO photographs and seven two-object composites. The archived detector accepted 77/80 single-object images and 14/20 two-object images, for a mean category accuracy of **0.83125**. [Reference images and crop coordinates](../../../evaluation/geneval/coco_val2014.jsonl) · [GenEval protocol](../../../evaluation/geneval/README.md)

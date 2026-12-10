# XLabs FLUX ControlNet Canny v3

Generate an image from a photograph and a prompt on one A100. Place the input photograph under the checkout's `outputs` directory.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/xlabs_flux_controlnet_canny_v3/run.sh --image /workspace/tianyi/models/xlabs_flux_controlnet_canny_v3/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/xlabs_flux_controlnet_canny_v3/bench.png
```

The native XLabs annotator resizes and pads the RGB photograph, applies Canny thresholds of 100 and 200, removes the padding, and resizes its output to 512 × 512.

The FLUX.1-dev backbone uses BF16 and CPU offload. The archived run used 12 denoising steps, guidance 4, true guidance 3, ControlNet weight 0.8 and an empty negative prompt. Each seed initializes the CUDA noise generator. [ControlNet weights](https://huggingface.co/XLabs-AI/flux-controlnet-canny-v3/tree/89efcb0f8e15c8d0d0912d93a4ff313e20db5eb6) · [XLabs inference code](https://github.com/XLabs-AI/x-flux/tree/47495425dbed499be1e8e5a6e52628b07349cba2) · [Sampling settings](config.json)

```sh
python3 evaluation/geneval/evaluate.py --model xlabs_flux_controlnet_canny_v3
```

The 100 fixed GenEval prompts use 93 original COCO photographs and seven two-object composites. The archived detector accepted 73/80 single-object images and 10/20 two-object images, for a mean category accuracy of **0.70625**. [Reference images and crop coordinates](../../../evaluation/geneval/coco_val2014.jsonl) · [GenEval protocol](../../../evaluation/geneval/README.md)

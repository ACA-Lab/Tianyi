# XLabs FLUX ControlNet HED v3

Generate an image from a photograph and a prompt on one A100. Place the input photograph under the checkout's `outputs` directory.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/xlabs_flux_controlnet_hed_v3/run.sh --image /workspace/tianyi/models/xlabs_flux_controlnet_hed_v3/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/xlabs_flux_controlnet_hed_v3/bench.png
```

The native XLabs HED detector runs its five projections on CUDA and fuses them into a 512 × 512 edge map. [Detector weights](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)

The FLUX.1-dev backbone uses BF16 and CPU offload. The archived run used 12 denoising steps, guidance 4, true guidance 3, ControlNet weight 0.8 and an empty negative prompt. Each seed initializes the CUDA noise generator. [ControlNet weights](https://huggingface.co/XLabs-AI/flux-controlnet-hed-v3/tree/d1f0a6313e162212e8e9271ff41ebaa1d42f49f7) · [XLabs inference code](https://github.com/XLabs-AI/x-flux/tree/47495425dbed499be1e8e5a6e52628b07349cba2) · [Sampling settings](config.json)

```sh
python3 evaluation/geneval/evaluate.py --model xlabs_flux_controlnet_hed_v3
```

The 100 fixed GenEval prompts use 93 original COCO photographs and seven two-object composites. The archived detector accepted 63/80 single-object images and 7/20 two-object images, for a mean category accuracy of **0.56875**. [Reference images and crop coordinates](../../../evaluation/geneval/coco_val2014.jsonl) · [GenEval protocol](../../../evaluation/geneval/README.md)

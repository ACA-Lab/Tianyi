# SDXL depth Control-LoRA, rank 128

Generate a 1024 × 1024 image from a prompt and a depth condition on one A100. Place the RGB reference under the checkout's `outputs` directory. DPT Hybrid MiDaS converts the reference to a 512 × 512 depth map.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/control_lora_depth_128_sdxl/run.sh --image /workspace/tianyi/models/control_lora_depth_128_sdxl/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/control_lora_depth_128_sdxl/bench.png
```

The native ComfyUI ControlNet loader applies the rank-128 depth weights at strength 1 over the full sampling interval. The SDXL graph starts from an empty latent and uses 30 Euler ancestral steps, the normal scheduler, CFG 8 and the negative prompt `black and white`. The archived run checked 1,227 tensors against the weights loaded by ComfyUI. [Control-LoRA](https://huggingface.co/stabilityai/control-lora/tree/75590eb0e7868d3d0f1581b5126d487b33c7fdb4) · [Depth estimator](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03) · [Workflow](workflow.json)

Run the full conditioned GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model control_lora_depth_128_sdxl
```

The 100 fixed prompts use 93 original COCO images and seven two-object composites. The archived detector marked 70/80 single-object and 6/20 two-object images correct, for a mean category accuracy of **0.5875**. The score measures object presence in this depth-conditioned task. [Reference photographs and crop coordinates](../../../evaluation/geneval/coco_val2014.jsonl) · [GenEval protocol](../../../evaluation/geneval/README.md)

# Beyond Reality Super Z-Image 3.0 BF16

The archived ComfyUI workflow generated 768 × 1024 images on one A100 using 12 euler steps on the simple schedule and CFG 1. The archived Qwen encoder was packed locally. All 398 tensor names, dtypes, shapes and tensor payloads match the public Comfy-Org file used here. The safetensors header differs. [Checkpoint](https://huggingface.co/Nurburgring/BEYOND_REALITY_Z_IMAGE/tree/86c0558acf83072afa3183b10beecda083dece37) · [Workflow](workflow.json)

```sh
bash tianyi/models/beyond_reality_z_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/beyond_reality_z_image/bench.png
```

GenEval accepted 80/80 single-object images and 17/20 two-object images. Mean category accuracy was **0.925**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model beyond_reality_z_image
```

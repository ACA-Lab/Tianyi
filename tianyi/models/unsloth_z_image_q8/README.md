# Unsloth Z-Image Q8_0

Load the Q8_0 Z-Image transformer with the City96 ComfyUI-GGUF node. The 398 tensors in the published Qwen 3 text encoder match the three encoder shards used for the archived run. The VAE uses FP32 and the denoiser computes in BF16. The run used one A100, 1024 × 1024, 50 Euler steps, the simple schedule and CFG 4. [Checkpoint](https://huggingface.co/unsloth/Z-Image-GGUF/tree/a84a5f4e7dcff6bc446c0a54a477a4a21aa800b0) · [Workflow](workflow.json)

```sh
bash tianyi/models/unsloth_z_image_q8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/unsloth_z_image_q8/bench.png
```

GenEval accepted 78/80 single-object images and 19/20 two-object images. Mean category accuracy was **0.9625**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model unsloth_z_image_q8
```

# Stable Diffusion 2.1 Base (Core ML index, CUDA)

The A100 run for M000414 used the Stable Diffusion 2.1 Base EMA checkpoint in ComfyUI. The model folder pins the upstream CUDA weight and the workflow used to generate the evaluation images. [Core ML release](https://huggingface.co/coreml-community/coreml-stable-diffusion-2-1-base) · [CUDA weight](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1-base/files)

The workflow uses FP16, 512 × 512 images, 50 Euler steps, the normal scheduler, CFG 7.5 and seeded CPU noise on one A100. [ComfyUI workflow](workflow.json)

```bash
bash tianyi/models/coreml_sd21_base_cuda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd21.png
python3 evaluation/geneval/evaluate.py --model coreml_sd21_base_cuda
```

Run `M000414-t2i-09` scored **0.73125** on all 100 prompts. [GenEval100 protocol](../../../evaluation/geneval/README.md)

# Leejet Z-Image-Turbo Q3_K

Generate 512 × 512 images with the Q3_K transformer and the BF16 Qwen3-4B encoder on one A100. The loader reshapes the image and caption padding vectors to the model’s expected (1, 3840) dimensions while preserving their values. The archived ComfyUI run used FP16 compute, 50 Euler steps, the simple schedule and CFG 7.5. [GGUF checkpoint](https://huggingface.co/leejet/Z-Image-Turbo-GGUF/tree/c61c0e422dc8b541b7548cf33a4ef8302b0f8085) · [Workflow](workflow.json)

```sh
bash tianyi/models/leejet_z_image_turbo_q3_k/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/leejet_z_image_turbo_q3_k/bench.png
```

GenEval accepted 75/80 single-object and 11/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.74375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model leejet_z_image_turbo_q3_k
```

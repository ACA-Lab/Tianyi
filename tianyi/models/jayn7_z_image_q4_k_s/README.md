# Z-Image Q4_K_S

Generate images on one A100 with the Q4_K_S transformer, Qwen3-4B encoder and native Z-Image VAE. The archived ComfyUI run used 1024 × 1024 pixels, 25 res_multistep sampling steps, the simple schedule, shift 3 and CFG 4. [GGUF checkpoint](https://huggingface.co/jayn7/Z-Image-GGUF/tree/a40d12f9689f5eabfccde9a84cfd51fce584dd5f) · [Workflow](workflow.json)

```sh
bash tianyi/models/jayn7_z_image_q4_k_s/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/jayn7_z_image_q4_k_s/bench.png
```

GenEval accepted 80/80 single-object and 17/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.925**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model jayn7_z_image_q4_k_s
```

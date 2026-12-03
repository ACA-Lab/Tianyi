# City96 Qwen-Image Q4_K_M

The archived ComfyUI workflow generated 1280 × 768 images on one A100 using 20 euler steps on the normal schedule and CFG 4.5. [Checkpoint](https://huggingface.co/city96/Qwen-Image-gguf/tree/e77babc55af111419e1714a7a0a848b9cac25db7) · [Workflow](workflow.json)

```sh
bash tianyi/models/city96_qwen_image_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/city96_qwen_image_q4_k_m/bench.png
```

GenEval accepted 80/80 single-object images and 20/20 two-object images. Mean category accuracy was **1**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model city96_qwen_image_q4_k_m
```

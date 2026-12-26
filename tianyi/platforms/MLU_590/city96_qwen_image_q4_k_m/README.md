# city96 Qwen-Image Q4_K_M on MLU590

This ComfyUI workflow uses the Q4_K_M release of Qwen-Image with an FP8 Qwen2.5-VL text encoder. It shares the A100 workflow and downloads the three pinned components from Hugging Face. The workflow generates 1280 × 768 images with 20 Euler steps, the normal schedule and CFG 4.5. The MLU590 run used one 80 GiB card. [Checkpoint](https://huggingface.co/city96/Qwen-Image-gguf/tree/e77babc55af111419e1714a7a0a848b9cac25db7)

```sh
bash tianyi/platforms/MLU_590/city96_qwen_image_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/city96_qwen_image/bench.png
```

The 100-image GenEval run scored **1.0** on both platforms. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model city96_qwen_image_q4_k_m
```

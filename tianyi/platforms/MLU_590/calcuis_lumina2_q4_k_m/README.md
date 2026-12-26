# Calcuis Lumina 2 Q4_K_M on MLU590

This Lumina 2 workflow uses the Calcuis GGUF transformer, an FP16 Gemma 2 2B text encoder and an FP8 VAE. The shared A100 graph generates 1024 × 1024 images with 25 `res_multistep` steps, the `simple` schedule, CFG 4 and shift 6. The runner downloads the three pinned files from Hugging Face. [Publisher files](https://huggingface.co/calcuis/lumina-gguf/tree/7e594eee76ffffdcc7240c81eb9686b73751481a)

```sh
bash tianyi/platforms/MLU_590/calcuis_lumina2_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/calcuis_lumina2/bench.png
```

The 100-image GenEval run scored **0.725** on MLU590 and **0.7625** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model calcuis_lumina2_q4_k_m
```

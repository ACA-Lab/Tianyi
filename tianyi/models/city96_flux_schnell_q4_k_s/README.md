# City96 FLUX.1 Schnell Q4_K_S

Generate images on one A100 with the publisher’s Q4_K_S transformer and the ComfyUI-GGUF loader. The archived workflow used 1024 × 1024 pixels, 4 Euler steps, the simple schedule, CFG 1 and FLUX guidance 0. [GGUF checkpoint](https://huggingface.co/city96/FLUX.1-schnell-gguf/tree/f495746ed9c5efcf4661f53ef05401dceadc17d2) · [Workflow](workflow.json)

```sh
bash tianyi/models/city96_flux_schnell_q4_k_s/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/city96_flux_schnell_q4_k_s/bench.png
```

GenEval accepted 79/80 single-object and 16/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model city96_flux_schnell_q4_k_s
```

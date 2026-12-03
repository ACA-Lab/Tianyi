# City96 FLUX.1 Dev Q4_K_S

Generate images on one A100 with the publisher’s Q4_K_S transformer and the ComfyUI-GGUF loader. The archived workflow used 1024 × 1024 pixels, 28 Euler steps, the simple schedule, CFG 1 and FLUX guidance 3.5. [GGUF checkpoint](https://huggingface.co/city96/FLUX.1-dev-gguf/tree/3c60ac659f4b1f2ab3ca8bd4488272069b36a148) · [Workflow](workflow.json)

```sh
bash tianyi/models/city96_flux_dev_q4_k_s/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/city96_flux_dev_q4_k_s/bench.png
```

GenEval accepted 79/80 single-object and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.94375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model city96_flux_dev_q4_k_s
```

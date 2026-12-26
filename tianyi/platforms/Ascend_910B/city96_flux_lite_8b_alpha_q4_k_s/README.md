# City96 FLUX.1 Lite 8B Alpha Q4_K_S on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/city96/flux.1-lite-8B-alpha-gguf) and follows the [ComfyUI workflow](../../../models/city96_flux_lite_8b_alpha_q4_k_s/workflow.json) for 28 Euler steps at 1024 × 1024.

```bash
bash tianyi/platforms/Ascend_910B/city96_flux_lite_8b_alpha_q4_k_s/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/city96_flux_lite_8b_alpha_q4_k_s/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model city96_flux_lite_8b_alpha_q4_k_s
```

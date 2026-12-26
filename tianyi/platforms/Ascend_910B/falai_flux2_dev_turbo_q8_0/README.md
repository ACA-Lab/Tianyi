# FALAI FLUX.2-dev Turbo Q8_0 on Ascend 910B

The [Q8_0 checkpoint](https://huggingface.co/alb3530/Flux.2-dev-FALAI-Turbo-Merged-GGUF) generates 768 × 768 images with eight Euler steps and guidance 4.

```bash
bash tianyi/platforms/Ascend_910B/falai_flux2_dev_turbo_q8_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/falai_flux2_dev_turbo_q8_0/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model falai_flux2_dev_turbo_q8_0
```

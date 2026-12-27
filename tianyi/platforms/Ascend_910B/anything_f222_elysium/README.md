# Anything F222 Elysium on Ascend 910B

Generate a 512 × 768 image with [Anything F222 Elysium](https://huggingface.co/NUROISEA/anything-mix) and the [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5).

```bash
bash tianyi/platforms/Ascend_910B/anything_f222_elysium/run.sh --prompt 'A girl with a yellow umbrella in the rain' --seed 42 --output /outputs/anything_f222_elysium.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model anything_f222_elysium
```

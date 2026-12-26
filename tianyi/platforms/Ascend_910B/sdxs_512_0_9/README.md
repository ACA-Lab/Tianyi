# SDXS 512 v0.9 on Ascend 910B

[SDXS 512 v0.9](https://huggingface.co/IDKiro/sdxs-512-0.9) generates a 512 × 512 image in one step with FP32 weights.

```bash
bash tianyi/platforms/Ascend_910B/sdxs_512_0_9/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxs_512_0_9/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sdxs_512_0_9
```

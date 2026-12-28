# Tune-A-VideKO Disney on Ascend 910B

[Disney](https://huggingface.co/kyujinpy/Tune-A-VideKO-disney) generates 14 frames at 512 × 512 and 8 fps with 50 PNDM steps and guidance 7.5.

```bash
bash tianyi/platforms/Ascend_910B/tuneavideko_disney/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/disney.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model tuneavideko_disney
```

The 15 [VBench](../../../../evaluation/vbench_t2v/) prompts scored **0.530035** across 16 dimensions.

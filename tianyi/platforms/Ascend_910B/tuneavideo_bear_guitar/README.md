# Tune-A-Video Bear Guitar on Ascend 910B

[Bear Guitar](https://huggingface.co/Tune-A-Video-library/mo-di-bear-guitar) generates 8 frames at 512 × 512 and 8 fps with 50 PNDM steps and guidance 7.5.

```bash
bash tianyi/platforms/Ascend_910B/tuneavideo_bear_guitar/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/bear.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model tuneavideo_bear_guitar
```

The 15 [VBench](../../../../evaluation/vbench_t2v/) prompts scored **0.660128** across 16 dimensions.

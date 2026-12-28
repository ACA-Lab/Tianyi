# Tune-A-Video Redshift Man Skiing on Ascend 910B

[Redshift Man Skiing](https://huggingface.co/Tune-A-Video-library/redshift-man-skiing) generates 8 frames at 512 × 512 and 8 fps with 50 PNDM steps and guidance 7.5.

```bash
bash tianyi/platforms/Ascend_910B/tuneavideo_redshift_man_skiing/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/skiing.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model tuneavideo_redshift_man_skiing
```

The 15 [VBench](../../../../evaluation/vbench_t2v/) prompts scored **0.708831** across 16 dimensions.

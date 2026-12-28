# Allegro on Ascend 910B

[Allegro](https://huggingface.co/rhymes-ai/Allegro/tree/c1b9207bb5cb79e2aa08f3d139c17d26c0de55b6) generates 88 frames at 1280 × 720 and 15 fps.
The BF16 transformer, T5 encoder and tiled FP32 VAE stay on one NPU.

```sh
tianyi/platforms/Ascend_910B/allegro/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model allegro
```

The mean over 16 [VBench dimensions](../../../../evaluation/vbench_t2v/) was **0.684980** across 15 clips (A100 **0.680551**).

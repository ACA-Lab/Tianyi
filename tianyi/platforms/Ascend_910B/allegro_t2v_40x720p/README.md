# Allegro T2V 40×720p on Ascend 910B

[Allegro](https://huggingface.co/rhymes-ai/Allegro-T2V-40x720P) generates 40 frames at 1280 × 720 and 15 fps. The BF16 transformer and T5 encoder stay on the NPU alongside the tiled FP32 VAE.

```bash
bash tianyi/platforms/Ascend_910B/allegro_t2v_40x720p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model allegro_t2v_40x720p
```

[VBench](../../../../evaluation/vbench_t2v/) uses 15 fixed prompts and seeds 42–56.

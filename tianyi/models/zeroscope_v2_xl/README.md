# Zeroscope v2 XL

Zeroscope 576w generates 24 frames at 576 × 320. The pipeline encodes them at 8 fps, decodes and bicubic-resizes them, then refines them with the XL video-to-video model at 1024 × 576. Both stages run in FP16 with DPM-Solver and the same CPU seed. The A100 run used 40 steps and CFG 9 for the base, then 30 steps, CFG 15 and strength 0.7 for XL. [Base weights](https://huggingface.co/cerspense/zeroscope_v2_576w) · [XL weights and license](https://huggingface.co/cerspense/zeroscope_v2_XL)

```sh
bash tianyi/models/zeroscope_v2_xl/run.sh --prompt 'A 3D model of a 1800s victorian house.' --seed 42 --output /outputs/zeroscope_v2_xl/house.mp4
python3 evaluation/vbench_t2v_100/evaluate.py
```

The archived evaluation used two A100s, with one independent 50-clip shard per GPU. VBench overall consistency on all 100 final XL clips was **0.22263288237154483**. [Evaluation](../../../evaluation/vbench_t2v_100)

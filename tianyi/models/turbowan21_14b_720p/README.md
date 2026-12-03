# TurboWan 2.1 14B 720p

The quantized Wan2.1 transformer uses four sampling steps with sparse linear attention (top-k ratio 0.1). [Publisher checkpoint](https://huggingface.co/TurboDiffusion/TurboWan2.1-T2V-14B-720P/tree/3710d5a0250fb1b9cc4ebff4fb28b5f7b0901ac2) · [TurboDiffusion implementation](https://github.com/thu-ml/TurboDiffusion/tree/e3d61360b0eeab60c5cd09ff7d6c1020cccc80b2)

```sh
bash tianyi/models/turbowan21_14b_720p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/turbowan21_14b_720p/sample.mp4
```

Run `M002104-t2v-07` used one A100 and seeds 42–56. All 15 clips decoded at 1280 × 720, with 81 frames at 16 fps. The mean across 16 VBench dimensions was **0.713236**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model turbowan21_14b_720p
```

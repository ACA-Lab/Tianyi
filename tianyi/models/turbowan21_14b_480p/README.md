# TurboWan 2.1 14B 480p

The quantized Wan2.1 transformer uses four sampling steps with sparse linear attention (top-k ratio 0.1). [Publisher checkpoint](https://huggingface.co/TurboDiffusion/TurboWan2.1-T2V-14B-480P/tree/2efcbc4fcfa180404a03d1ea654dccf09bdb3560) · [TurboDiffusion implementation](https://github.com/thu-ml/TurboDiffusion/tree/e3d61360b0eeab60c5cd09ff7d6c1020cccc80b2)

```sh
bash tianyi/models/turbowan21_14b_480p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/turbowan21_14b_480p/sample.mp4
```

Run `M002103-t2v-03` used one A100 and seeds 42–56. All 15 clips decoded at 832 × 480, with 81 frames at 16 fps. The mean across 16 VBench dimensions was **0.682152**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model turbowan21_14b_480p
```

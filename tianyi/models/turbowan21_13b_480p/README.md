# TurboWan 2.1 1.3B 480p

The full-precision checkpoint uses sparse linear attention with a top-k ratio of 0.1, four sampling steps and the model’s standard normalization layers. [Publisher weights](https://huggingface.co/TurboDiffusion/TurboWan2.1-T2V-1.3B-480P/tree/604763ecc3021988497f38c421fc9fc9a1bac1a8) · [TurboDiffusion](https://github.com/thu-ml/TurboDiffusion/tree/e3d61360b0eeab60c5cd09ff7d6c1020cccc80b2)

```sh
bash tianyi/models/turbowan21_13b_480p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/turbowan21_13b_480p/sample.mp4
```

Run `M002102-t2v-vbench15-20261113` split 15 prompts across three A100s, one GPU per clip. Seeds were 42–56. All clips decoded at 832 × 480, 33 frames and 16 fps. The 16-dimension VBench mean was **0.687967**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model turbowan21_13b_480p
```

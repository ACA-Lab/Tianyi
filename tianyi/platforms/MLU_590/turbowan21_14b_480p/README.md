# TurboWan 2.1 14B 480P on MLU590

TurboWan is a distilled Wan2.1 text-to-video model. This variant uses the publisher's prequantized INT8 checkpoint and four sampling steps with sparse linear attention at a top-k ratio of 0.1. The shared image builds the INT8 matrix multiplication kernel for MLU590 and downloads the model, VAE and text encoder from Hugging Face. The original FP64 sampling update runs on CPU. [Checkpoint](https://huggingface.co/TurboDiffusion/TurboWan2.1-T2V-14B-480P/tree/2efcbc4fcfa180404a03d1ea654dccf09bdb3560) · [TurboDiffusion](https://github.com/thu-ml/TurboDiffusion/tree/e3d61360b0eeab60c5cd09ff7d6c1020cccc80b2)

## Inference

Run from the repository root. The command writes an 832 × 480 MP4 with 81 frames at 16 fps.

```sh
bash tianyi/platforms/MLU_590/turbowan21_14b_480p/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/turbowan21_14b_480p/sample.mp4
```

## Evaluation

The evaluator generates clips for the 15 fixed VBench prompts and scores all 16 dimensions. The archived MLU590 mean was **0.695162**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model turbowan21_14b_480p
```

Videos and `vbench_metrics.json` are saved under `outputs/turbowan21_14b_480p/vbench-t2v15-mlu590/`.

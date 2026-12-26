# TurboWan 2.1 1.3B 480p on MLU590

[TurboWan 2.1 1.3B](https://huggingface.co/TurboDiffusion/TurboWan2.1-T2V-1.3B-480P/tree/604763ecc3021988497f38c421fc9fc9a1bac1a8) generates a 33-frame video from a prompt in four steps. Each clip is 832 × 480 at 16 fps. Both platforms use the [unquantized checkpoint and standard normalization](../../../models/turbowan21_13b_480p/config.json) with a sparse attention top-k ratio of 0.1.

## Inference

The first run downloads the transformer, [Wan VAE and text encoder](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) from Hugging Face. The MLU runs the networks. The host computes the FP64 sampling updates and reconstructs the five noise draws from the seed.

```sh
bash tianyi/platforms/MLU_590/turbowan21_13b_480p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/turbowan21_13b_480p/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with seeds 42–56. The mean across 16 dimensions was **0.690537** on MLU590 and **0.687967** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model turbowan21_13b_480p
```

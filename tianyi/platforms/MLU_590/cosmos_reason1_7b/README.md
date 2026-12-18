# Cosmos Reason1 7B on MLU590

[NVIDIA Cosmos Reason1](https://huggingface.co/nvidia/Cosmos-Reason1-7B) answers questions about actions and objects in videos. It reads four frames per second and runs BF16 inference with SDPA on one MLU590.

## Setup

The A100 and MLU590 runs use the same seed and sampling stream. If your shared `HF_HOME` has no `tianyi/a100-exponential/seed1-152064.f32`, run this once on an A100 with PyTorch 2.6 and CUDA 12.4. The file holds 2.03 GiB of random draws.

```bash
python3 -m scripts.build_mlu590_exponential
```

## Inference

Put your video in `outputs/clip.mp4`. The first run downloads the checkpoint from Hugging Face and saves the answer in `outputs/answer.txt`.

```bash
bash tianyi/platforms/MLU_590/cosmos_reason1_7b/run.sh --video /outputs/clip.mp4 --prompt 'What does the robot move first?' --output /outputs/answer.txt
```

## RoboVQA

```bash
python3 evaluation/robovqa/evaluate_MLU590.py --model cosmos_reason1_7b
```

The evaluator downloads [RoboVQA](https://huggingface.co/datasets/nvidia/Cosmos-Reason1-Benchmark), asks all 110 questions and uses NVIDIA's answer parser. See `outputs/cosmos_reason1_7b/robovqa-mlu590/metrics.json` for accuracy and `predictions.jsonl` for individual answers.

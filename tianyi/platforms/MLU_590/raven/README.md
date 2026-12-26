# RAVEN 1.3B on MLU590

[RAVEN](https://github.com/YanzuoLu/RAVEN/tree/927255c3c7f52ff4513a456f1cfe68726f68d919) is a text-to-video model with a four-step consistency sampler. The MLU runner uses the [A100 settings](../../../models/raven/trial.yaml), including shift 5, CFG 3 and BF16 mixed precision. The CPU computes the FP64 rotary embeddings.

## Inference

The first run downloads the [RAVEN checkpoint](https://huggingface.co/mvp-lab/RAVEN) and the [Wan2.1 VAE, text encoder and tokenizer](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). The author releases RAVEN under CC BY-NC 4.0. The output has 81 frames at 832 × 480 and 16 fps.

```sh
bash tianyi/platforms/MLU_590/raven/run.sh --prompt 'a person swimming in ocean' \
    --seed 42 --output /outputs/raven.mp4
```

## Evaluation

The [VBench runner](../../../../evaluation/vbench_t2v/README.md) generates one clip per prompt with seeds 42–56 and reports the mean of 16 dimension scores.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model raven
```

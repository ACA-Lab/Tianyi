# commaVQ GPT-2 Medium on MLU590

commaVQ encodes camera frames with an FP32 VQ encoder and uses a BF16 GPT-2
model to predict the next frame's tokens. Give the model 19 front-camera
frames and the observed 20th frame. It writes an NPZ with logits and token IDs
for that last frame. [Checkpoint](https://huggingface.co/commaai/commavq-gpt2m/tree/bda53e06e6d4cb0e5deaeb2ac62a6875ae3f52a6)

## Inference

Example inputs · [road-00.jpg](../../../models/commavq_gpt2m/road-00.jpg) through [road-19.jpg](../../../models/commavq_gpt2m/road-19.jpg)

```bash
bash tianyi/platforms/MLU_590/commavq_gpt2m/run.sh \
  --frames /workspace/tianyi/models/commavq_gpt2m/road-{00..19}.jpg \
  --output /outputs/next-frame.npz
```

## Evaluation

```sh
python3 evaluation/nuscenes_commavq/evaluate_MLU590.py --model commavq_gpt2m
```

The evaluator reports mean negative log-likelihood and perplexity across 429
windows from two nuScenes mini validation scenes. [Dataset](../../../../evaluation/nuscenes_commavq/README.md)

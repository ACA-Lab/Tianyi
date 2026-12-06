# ImageReward on MLU590

ImageReward gives a scalar reward to an image and its text prompt. Higher scores indicate stronger predicted human preference for that prompt. The launcher uses the published FP32 model and downloads the pinned checkpoint and BERT tokenizer. [Model and weights](https://huggingface.co/zai-org/ImageReward/tree/5736be03b2652728fb87788c9797b0570450ab72)

```bash
bash tianyi/platforms/MLU_590/image_reward/run.sh --prompt 'a boat on a lake' --image /outputs/boat.png
```

```bash
python3 evaluation/image_reward/evaluate_MLU590.py --model image_reward
```

The evaluator downloads the official 466 prompt groups and scores their images on MLU590. It measures agreement with human preferences over 6,399 pairs and writes group scores and accuracy to `outputs/image_reward/image_reward_mlu590/`. The archived MLU590 run matched 4,168 pairs and the A100 run matched 4,169 pairs. [Test data and scoring](../../../../evaluation/image_reward/README.md)

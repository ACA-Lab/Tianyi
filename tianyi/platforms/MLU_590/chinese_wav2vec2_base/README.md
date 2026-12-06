# Chinese Wav2Vec2 Base on MLU590

Chinese Wav2Vec2 Base is a self-supervised speech model. It takes mono 16 kHz audio and writes projected acoustic features as a Torch tensor. The MLU590 port uses the same FP32 checkpoint and feature extractor as A100. [Model and feature extractor](https://huggingface.co/TencentGameMate/chinese-wav2vec2-base/tree/3991242c806928916fff4a8c0e4f76acf661b743)

## Inference

With the shared MLU590 image, place the recording in the output mount and run from the repository root.

```sh
bash tianyi/platforms/MLU_590/chinese_wav2vec2_base/run.sh --audio /outputs/example.wav --output /outputs/features.pt
```

## Evaluation

The evaluator downloads the same 100 AISHELL-1 recordings used on A100 and scores the masked pretraining objective. The archived MLU590 run recorded **2.432706 loss per masked frame** across 1,973 frames. [Dataset and scoring](../../../../evaluation/aishell1_pretraining/README.md)

```sh
python3 evaluation/aishell1_pretraining/evaluate_MLU590.py --model chinese_wav2vec2_base
```

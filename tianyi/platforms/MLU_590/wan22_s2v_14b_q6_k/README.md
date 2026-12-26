# Wan2.2 S2V 14B Q6_K on MLU590

Wan2.2 S2V animates a portrait from a speech clip and a text prompt. The shared image downloads the Q6_K model, FP16 UMT5, Wan VAE and Wav2Vec2 encoder from Hugging Face. ComfyUI generates 77 silent frames at 832 × 480 and 16 fps using 40 UniPC steps. [Checkpoint](https://huggingface.co/QuantStack/Wan2.2-S2V-14B-GGUF/tree/f3e3bb574e18741431bc6ba84892f06286c29328) · [Workflow](../../../models/wan22_s2v_14b_q6_k/workflow.json)

## Inference

The MLU runner uses two weight offload streams and the native fused kernel for long Wan self-attention.

Example inputs · [portrait.jpg](../../../models/wan22_s2v_14b_q6_k/portrait.jpg) · [sample-speech.wav](../../../models/wan22_s2v_14b_q6_k/sample-speech.wav)

```sh
bash tianyi/platforms/MLU_590/wan22_s2v_14b_q6_k/run.sh \
  --image /workspace/tianyi/models/wan22_s2v_14b_q6_k/portrait.jpg \
  --audio /workspace/tianyi/models/wan22_s2v_14b_q6_k/sample-speech.wav --seed 42 \
  --output /outputs/portrait.mp4
```

## Evaluation

The evaluator prepares the fixed portrait and 15 LibriSpeech clips. It scores a copy of each video with the conditioning speech over their shared interval and writes the mean and individual results to `metrics.json`. The archived MLU590 SyncNet distance was **8.537426**, where lower is better. [Evaluation protocol](../../../../evaluation/wan_s2v_syncnet/README.md)

```sh
python3 evaluation/wan_s2v_syncnet/evaluate_MLU590.py --model wan22_s2v_14b_q6_k
```

# Krea 2 ReID on MLU590

Krea 2 ReID edits a reference image while preserving the subject's identity. The MLU590 runner uses the same Krea 2 Turbo base, ReID LoRA at scale 1 and sampling settings as the A100 runner. It produces a 512 × 512 image in eight FlowMatch Euler steps with guidance 0 and KV cache disabled. The reference image is preprocessed on the CPU before generation on MLU590.

[Base weights](https://modelscope.cn/models/krea/Krea-2-Turbo) · [ReID LoRA and pipeline](https://huggingface.co/yijunwang2/krea2-reid/tree/121fb0183944f1befeb712d92e9ca07d0e282088)

## Inference

The runner downloads the pinned weights from ModelScope and Hugging Face.

Example input · [portrait.jpg](../../../models/krea2_reid/portrait.jpg)

```bash
tianyi/platforms/MLU_590/krea2_reid/run.sh \
  --image /workspace/tianyi/models/krea2_reid/portrait.jpg \
  --prompt 'Give the subject a blue jacket.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model krea2_reid
```

The [50-image ImgEdit run](../../../../evaluation/imgedit/README.md) scored 0.598 on MLU590 and 0.578 on A100.

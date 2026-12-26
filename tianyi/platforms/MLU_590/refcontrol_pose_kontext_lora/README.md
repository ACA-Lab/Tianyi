# RefControl Pose Kontext LoRA on MLU590

This FLUX.1 Kontext adapter uses a character reference and a pose drawing. The runner places the resized 512 × 512 source beside the fixed benchmark pose. It generates a 720 × 720 image with BF16, 20 FlowMatch Euler steps, and guidance 3.5. The pinned [LoRA](https://huggingface.co/thedeoxen/refcontrol-flux-kontext-reference-pose-lora/tree/34dbf37679158c536eb89ad822b2780bb418c1bb) and [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33) download on first use.

## Inference

Example input · [avatar.png](../../../models/refcontrol_pose_kontext_lora/avatar.png)

```bash
tianyi/platforms/MLU_590/refcontrol_pose_kontext_lora/run.sh \
  --image /workspace/tianyi/models/refcontrol_pose_kontext_lora/avatar.png \
  --prompt 'Place this character in the reference pose.' \
  --seed 42 --output /outputs/posed.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model refcontrol_pose_kontext_lora
```

The 50 archived ImgEdit cases scored 0.690 on MLU590 and 0.686 on A100.

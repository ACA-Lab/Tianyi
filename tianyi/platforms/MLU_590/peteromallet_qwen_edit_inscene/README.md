# Qwen Image Edit InScene on MLU590

InScene generates a new shot from a reference image. This runner uses
the BF16 Qwen Image Edit base with the InScene 0.7 LoRA. It adds the
author's scene prompt prefix and uses 50 FlowMatch Euler steps with
true CFG 4 at 512 × 512.
[Author model and usage](https://huggingface.co/peteromallet/Qwen-Image-Edit-InScene/tree/633967b3b1de7dcdac588470f0ba4ab66e1cb291)

Example input · [kitchen-00.jpg](../../../models/peteromallet_qwen_edit_inscene/kitchen-00.jpg)

```bash
bash tianyi/platforms/MLU_590/peteromallet_qwen_edit_inscene/run.sh \
  --image /workspace/tianyi/models/peteromallet_qwen_edit_inscene/kitchen-00.jpg \
  --prompt 'Show the kitchen from a closer angle.' \
  --seed 42 --output /outputs/scene.png
```

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model peteromallet_qwen_edit_inscene
```

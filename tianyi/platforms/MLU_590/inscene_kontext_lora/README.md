# InScene Kontext LoRA on MLU590

This FLUX.1 Kontext adapter creates a different shot within an existing scene. The runner fits the RGB source to 512 × 512 with Lanczos and uses BF16, FlowMatch Euler with 20 steps, and guidance 3.5. The pinned [LoRA](https://huggingface.co/peteromallet/Flux-Kontext-InScene/tree/b49f4c12b2e5e28aab6c7283c1a4e1eced0e728a) matches the scored ModelScope weight. The [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33) and LoRA download on first use.

## Inference

The runner adds the adapter's trigger phrase to the prompt.

Example input · [kitchen-00.jpg](../../../models/inscene_kontext_lora/kitchen-00.jpg)

```bash
tianyi/platforms/MLU_590/inscene_kontext_lora/run.sh \
  --image /workspace/tianyi/models/inscene_kontext_lora/kitchen-00.jpg \
  --prompt 'Show the kitchen from a closer angle.' \
  --seed 42 --output /outputs/shot.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model inscene_kontext_lora
```

The 50 archived ImgEdit cases scored 0.714 on MLU590 and 0.690 on A100.

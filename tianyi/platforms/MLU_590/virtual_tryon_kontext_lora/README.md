# Virtual Try-On Kontext LoRA on MLU590

This LoRA adapts FLUX.1 Kontext to virtual try-on. Supply the full source image and describe the clothing edit. The launcher applies the adapter's `wear it` trigger, fuses the LoRA before moving the BF16 pipeline to the card, and runs 28 steps with guidance 2.5. The runner downloads the pinned Kontext base and [author adapter](https://huggingface.co/ovi054/virtual-tryon-kontext-lora/tree/b6a6fad949117db9a8eba3ece97ac6e53aa904bd).

Example input · [outfit-board.png](../../../models/virtual_tryon_kontext_lora/outfit-board.png)

```sh
bash tianyi/platforms/MLU_590/virtual_tryon_kontext_lora/run.sh \
  --image /workspace/tianyi/models/virtual_tryon_kontext_lora/outfit-board.png \
  --prompt 'Put the reference outfit on the person.' \
  --seed 42 --output /outputs/output.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model virtual_tryon_kontext_lora
```

Evaluation uses the fixed 50-image ImgEdit-Bench subset and scores each source and result against the original instruction with the BF16 ImgEdit Judge. See the [evaluation protocol](../../../../evaluation/imgedit/README.md).

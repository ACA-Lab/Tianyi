# TryOn7 Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 768 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 393,216 pixels, disabled automatic resizing and each fixture's CUDA seed. The model and Judge both receive the original fixture instruction. [LoRA revision](https://huggingface.co/xuminglong/kontext-tryon7/tree/11c4a2fa9eb82acad8005aa8c1d6e1c5c13adc3d) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [outfit-board.png](outfit-board.png)

```sh
bash tianyi/models/tryon7_kontext_lora/run.sh \
  --image /workspace/tianyi/models/tryon7_kontext_lora/outfit-board.png \
  --prompt 'Put the reference outfit on the person.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model tryon7_kontext_lora
```

Archived run `M002293-edit-27` generated and scored all 50 images. Its ImgEdit Judge mean was **3.31/5 (0.662)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)

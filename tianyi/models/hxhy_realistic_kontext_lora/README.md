# HXHY Realistic Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. The runner takes the left third of each RGB fixture, center-crops it and resizes it to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model and Judge both receive the original fixture instruction. [LoRA revision](https://huggingface.co/xiaolxl/HXHY-Asian-style-realism-Realistic-KontextLoRA/tree/1d56c3a1ab87ee09de8a9860c85c58f5eb3559e4) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [sailboat-panels.png](sailboat-panels.png)

```sh
bash tianyi/models/hxhy_realistic_kontext_lora/run.sh \
  --image /workspace/tianyi/models/hxhy_realistic_kontext_lora/sailboat-panels.png \
  --prompt 'A photograph of a small sailboat on a mountain lake.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model hxhy_realistic_kontext_lora
```

Archived run `M002269-edit-09` generated and scored all 50 images. Its ImgEdit Judge mean was **2.87/5 (0.574)**. The 17 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)

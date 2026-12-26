# Depth Reference Fusion Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. The pipeline receives the original RGB fixture and chooses the output dimensions. The VAE uses tiled decoding. Sampling uses the FlowMatch Euler scheduler, 28 steps, guidance 2.5, a maximum area of 1,048,576 pixels, enabled automatic resizing and each fixture's CUDA seed. The model and Judge both receive the original fixture instruction. [LoRA revision](https://huggingface.co/thedeoxen/FLUX.1-Kontext-dev-reference-depth-fusion-LORA/tree/aae28c900c9b1566a944253f054990b5fbb1e64f) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

The example pairs an RGB view on the left with its depth map on the right.

Example input · [room-rgb-depth.png](room-rgb-depth.png)

```sh
bash tianyi/models/depth_reference_fusion_kontext_lora/run.sh \
  --image /workspace/tianyi/models/depth_reference_fusion_kontext_lora/room-rgb-depth.png \
  --prompt 'Turn the two spheres into polished brass.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model depth_reference_fusion_kontext_lora
```

Archived run `M002063-edit-19` generated and scored all 50 images. Its ImgEdit Judge mean was **3.62/5 (0.724)**. The 13 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)

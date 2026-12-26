# Fuse It Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model receives the prefix `Fuse this image into background` followed by the fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/gokaygokay/Fuse-it-Kontext-Dev-LoRA/tree/8d228175f01e7ac52c57568a8bbe083a14b6bebf) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [warm-studio.jpg](warm-studio.jpg)

```sh
bash tianyi/models/fuse_it_kontext_lora/run.sh \
  --image /workspace/tianyi/models/fuse_it_kontext_lora/warm-studio.jpg \
  --prompt 'Blend the blue box into the room.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model fuse_it_kontext_lora
```

The released checkpoint contains a rank-16 output projection. The archived loader supplied two all-zero LoRA tensors for the missing final adaptive normalization branch required by the pinned Diffusers converter.

Archived run `M000726-edit-22` generated and scored all 50 images. Its ImgEdit Judge mean was **3.42/5 (0.684)**. The 16 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)

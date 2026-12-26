# Fuse It Kontext LoRA

Fuse It uses FLUX.1 Kontext to blend a source image into a background described by the edit prompt. Both platforms use the BF16 base and the same LoRA, Lanczos center crop to 512 × 512, 20 FlowMatch Euler steps, guidance 3.5, and a seeded device generator. The C500 loader copies the base tensors into owned CPU storage before installing model offload. [Published adapter](https://huggingface.co/gokaygokay/Fuse-it-Kontext-Dev-LoRA/tree/8d228175f01e7ac52c57568a8bbe083a14b6bebf) · [Base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Build the shared C500 image and select the assigned render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [warm-studio.jpg](../../../models/fuse_it_kontext_lora/warm-studio.jpg)

```bash
bash tianyi/platforms/MUXI_C500/fuse_it_kontext_lora/run.sh \
  --image /workspace/tianyi/models/fuse_it_kontext_lora/warm-studio.jpg \
  --prompt 'Blend the blue box into the room.' \
  --seed 42 --output /outputs/fused.png
```

The evaluator uses the 50 frozen ImgEdit fixtures and passes the original instructions to the Judge. The accepted C500 run scored **0.660**. [Evaluation protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model fuse_it_kontext_lora
```

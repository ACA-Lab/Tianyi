# ICEdit MoE LoRA on MetaX C500

[ICEdit MoE](https://huggingface.co/sanaka87/ICEdit-MoE-LoRA) edits an image
by placing two copies side by side, masking the right half and cropping the
edited half. It uses the [A100 configuration](../../../models/icedit_moe_lora/config.json)
and the [authors' Diffusers and PEFT implementations](https://github.com/River-Zhang/ICEdit).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. Accept the [FLUX.1 Fill terms](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev)
and set `HF_TOKEN` for the first download.

Example input · [castle.jpg](../../../models/icedit_moe_lora/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/icedit_moe_lora/run.sh \
  --image /workspace/tianyi/models/icedit_moe_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

Both platforms use the same [editing function](../../../models/icedit_normal_lora/infer.py).
It fits the source to a width of 512 pixels and builds a 1024-pixel-wide pair.
The BF16 pipeline uses model CPU offload, a CPU generator, 28 steps and
guidance 50. C500 computes the VAE encoder's first projection in FP32 and
its last projection in BF16.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits against
the source photos and instructions with seeds 42–91. The normalized mean
was **0.654** on C500 and **0.630** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model icedit_moe_lora
```

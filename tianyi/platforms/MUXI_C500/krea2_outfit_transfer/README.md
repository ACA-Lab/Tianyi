# Krea 2 Outfit Transfer on MetaX C500

Krea 2 uses the [outfit LoRA](https://huggingface.co/AliveAi/Krea-2-Edit-Outfit-Transfer)
to dress the person in the first image in the garment from the second.
The A100 and C500 pipelines use the same Krea VAE configuration with
[Qwen-Image weights](https://huggingface.co/Qwen/Qwen-Image/tree/main/vae).
C500 processes attention heads in four groups to reduce peak memory.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `MUXI_RENDER_DEVICE` to the assigned render node and export an `HF_TOKEN`
with access to [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo).

The launcher downloads the weights and processor on first use.

Example inputs · [avatar-person.jpg](../../../models/krea2_outfit_transfer/avatar-person.jpg) · [example-shirt.png](../../../models/krea2_outfit_transfer/example-shirt.png)

```bash
tianyi/platforms/MUXI_C500/krea2_outfit_transfer/run.sh \
  --image /workspace/tianyi/models/krea2_outfit_transfer/avatar-person.jpg \
          /workspace/tianyi/models/krea2_outfit_transfer/example-shirt.png \
  --prompt 'Dress the person in the reference shirt.' \
  --seed 42 --output /outputs/tryon.png
```

## Evaluation

The [VITON-HD evaluation](../../../../evaluation/viton_hd_edit/README.md)
uses 50 unpaired examples and CPU seeds 42–91. Both platforms generate
768 × 1152 images in BF16 with eight steps, guidance 0 and reference
encoding enabled.

```bash
python3 -m evaluation.viton_hd_edit.evaluate_MUXIC500 --model krea2_outfit_transfer
```

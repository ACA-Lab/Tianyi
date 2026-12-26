# Versatile Diffusion Dual Guided

The dual-guided pipeline combines the image and text UNet attention blocks from the same published snapshot. It consumes the full RGB source and instruction with text-to-image strength 0.75, 50 DDIM steps, guidance 7.5 and a fixture-seeded CUDA generator. Output size is 512 × 512.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/versatile_diffusion_dual_guided/run.sh \
  --image /workspace/tianyi/models/versatile_diffusion_dual_guided/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model versatile_diffusion_dual_guided
```

The single-A100 run used FP16, Diffusers 0.36.0 and Transformers 4.57.1. This entry loads the archived flat text UNet through its Diffusers implementation and adapts the unused encoder-mask argument on the dual-attention instances. All 17 selected inference files match the pinned weights and component metadata. [Model revision](https://huggingface.co/shi-labs/versatile-diffusion/tree/2926f8e11ea526b562cd592b099fcf9c2985d0b7)

Archived run `M001852-edit-04` generated and scored 50 images. Its ImgEdit Judge mean was **2.59/5 (0.518)**. The 15 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)

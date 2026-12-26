# NVIDIA ChronoEdit 14B

M001405 uses a BF16 denoiser, a float32 CLIP vision encoder, UniPC flow shift 5, model CPU offload and Wan VAE tiling. [Base model](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers/tree/26b33e0d056203dc30c733ad02b86ac225eb17d5)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/chronoedit_14b/run.sh \
  --image /workspace/tianyi/models/chronoedit_14b/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model chronoedit_14b
```

The archived workflow resized each RGB source to 768 × 512 with Lanczos, generated five 768 × 512 frames at 50 steps and CFG 5 with temporal reasoning disabled, and scored the final frame. Run `M001405-edit-113` used CUDA seeds 42–91 on one A100. The ImgEdit Judge mean over 50 edits was **3.38/5 = 0.676**, including 13 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)

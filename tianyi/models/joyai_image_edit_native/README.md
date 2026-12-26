# JoyAI-Image-Edit on four A100 GPUs

M000938 uses the author’s native transformer, JoyAI-Image-Und text encoder and Wan VAE. The archived ImgEdit run enabled FSDP across four ranks with resharding after each forward pass. It used BF16, FlashAttention, the 1024 base-size bucket, 50 steps and guidance 4.0, with prompt rewriting disabled. The VAE uses implicit spatial convolution padding to limit memory at the full scored resolution. [Author code](https://github.com/jd-opensource/JoyAI-Image/tree/0dc5673f3a124d8a064f06daecc4300a4eb76b98) · [Checkpoint and inference configuration](https://huggingface.co/jdopensource/JoyAI-Image-Edit/tree/20af57b100ab1f71b73daab5e96d293d8bf8ab5f)

Example input · [castle.jpg](castle.jpg)

```sh
GPU_ID=0,1,2,3 bash tianyi/models/joyai_image_edit_native/run.sh \
  --image /workspace/tianyi/models/joyai_image_edit_native/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model joyai_image_edit_native
```

Run `M000938-edit-15` scored 50 edited images with their original instructions and seeds 42–91. Its ImgEdit Judge mean was **4.21/5 = 0.842**, with 13 responses that violated the Judge’s score-order instruction. [Benchmark and Judge](../../../evaluation/imgedit/README.md)

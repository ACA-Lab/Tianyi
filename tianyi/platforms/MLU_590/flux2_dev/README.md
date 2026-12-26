# FLUX.2 [dev] on MLU590

[FLUX.2 [dev]](https://huggingface.co/black-forest-labs/FLUX.2-dev/tree/26afe3a78bb242c0a8bb181dcc8937bb16e5c66c) edits a reference image from a text instruction. The launcher downloads the BF16 checkpoint from Hugging Face. Sign in with an account that has access to the model.

## Inference

One MLU590 runs the text encoder, transformer and VAE in turn. Inactive components stay in host memory.

Example input · [castle.jpg](../../../models/flux2_dev/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/flux2_dev/run.sh \
  --image /workspace/tianyi/models/flux2_dev/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/flux2_dev/winter.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and seeds 42–91. The [A100 configuration](../../../models/flux2_dev/config.json) sets 50 steps, guidance 4 and a 512-token limit. Caption upsampling is off.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_dev
```

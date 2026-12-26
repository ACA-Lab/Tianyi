# OmniGen v1 on MLU590

OmniGen edits a photo from a text instruction. The runner adds the
image token to the prompt and uses the [author's sampler](https://github.com/VectorSpaceLab/OmniGen/tree/d4752019ae16741dc3801fd4989432aad4c81a4f)
with a BF16 transformer and FP32 VAE.

## Inference

The first run downloads [OmniGen v1 and its VAE](https://huggingface.co/Shitao/OmniGen-v1/tree/58e249c7c7634423c0ba41c34a774af79aa87889).

Example input · [castle.jpg](../../../models/omnigen_v1/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/omnigen_v1/run.sh \
  --image /workspace/tianyi/models/omnigen_v1/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/omnigen_v1/watercolor.png
```

Both platforms use [1024 × 1024, 50 steps, text guidance 2.5 and image
guidance 1.6](../../../models/omnigen_v1/config.json). The seed controls
the initial diffusion noise. The VAE uses the default device random
stream, so repeated runs can differ.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model omnigen_v1
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scored 50 edits
with seeds 42–91. The mean was **3.18/5 (0.636)** on MLU590 and
**3.27/5 (0.654)** on A100.

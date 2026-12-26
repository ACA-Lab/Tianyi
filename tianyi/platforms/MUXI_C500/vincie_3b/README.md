# VINCIE-3B on MetaX C500

[VINCIE](https://github.com/ByteDance-Seed/VINCIE/tree/c2f7ea1ef4ad8aaa3f02fd1bb2958c5e5bd5645b)
edits a photograph from a text instruction. It uses a 3B diffusion
transformer, a 14B text encoder and a VAE. The author’s resolution-256
setting scales the image by area and preserves its aspect ratio before
cropping to the model’s stride.

## Inference

[Build the shared image](../README.md#setup) and select one card with
`MUXI_RENDER_DEVICE`. The VAE encoder and parts of the first transformer
block run on a host CPU with AVX-512. Follow the
[one-time table export](../ctm_lsun_bedroom/README.md#inference) to put
`a100-trig.npz` and `ctm/` in `outputs/` for noise, normalization and
rotary embeddings. The launcher downloads the
[weights](https://huggingface.co/ByteDance-Seed/VINCIE-3B/tree/1ebf63de1f0eefbe4555efe34a730fd3ade3d56c).

Example input · [castle.jpg](../../../models/vincie_3b/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/vincie_3b/run.sh \
  --image /workspace/tianyi/models/vincie_3b/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/clay.png
```

The [A100 configuration](../../../models/vincie_3b/config.json) uses
50 Euler steps and guidance 7.5. The three models use BF16 weights.
The CPU encoder accumulates 3D convolutions in FP32 and returns BF16
activations. Decoding runs on the card.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs one editing
session for each of the 50 source images and averages the Judge scores.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model vincie_3b
```

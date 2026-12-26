# FLUX.2 [dev] on MetaX C500

FLUX.2 [dev] edits a reference image from a text instruction. C500 uses the same BF16 pipeline as A100, with sequential CPU offload, 50 denoising steps and guidance 4. The reference image determines the output size.

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node. Accept the model terms on Hugging Face and set `HF_TOKEN` before the first run. [Checkpoint and access terms](https://huggingface.co/black-forest-labs/FLUX.2-dev/tree/26afe3a78bb242c0a8bb181dcc8937bb16e5c66c)

Example input · [castle.jpg](../../../models/flux2_dev/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_dev/run.sh \
  --image /workspace/tianyi/models/flux2_dev/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Generate the 50 ImgEdit outputs on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_dev --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_dev --phase generate
```

Share or copy `outputs/flux2_dev/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_dev --phase score --a100-judge
```

The accepted C500 run scored **0.802** on the same 50 samples as A100, which scored **0.774**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

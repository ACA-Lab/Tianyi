# FLUX.2 Klein 4B on MetaX C500

FLUX.2 Klein 4B edits a reference image from a text instruction. C500 uses the same BF16 pipeline as A100, with model CPU offload and four denoising steps at 1024 × 1024, guidance 1. The first run downloads the pinned [FLUX.2 Klein 4B weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

Example input · [castle.jpg](../../../models/flux2_klein_4b_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_4b_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_4b_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Generate the 50 ImgEdit outputs on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_4b_edit --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_4b_edit --phase generate
```

Share or copy `outputs/flux2_klein_4b_edit/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_4b_edit --phase score --a100-judge
```

The accepted C500 run scored **0.792** on the same 50 samples as A100, which scored **0.824**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

# FLUX.2 Klein Base 9B on MetaX C500

FLUX.2 Klein Base 9B edits a reference image from a text instruction. The shared inference code uses BF16 with model CPU offload, 50 denoising steps and guidance 4 at 1024 × 1024.

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. Accept the model terms on Hugging Face and set `HF_TOKEN` before the first run. [C500 setup](../whitebox_cartoonizer/README.md) · [Checkpoint and access terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)

Example input · [castle.jpg](../../../models/flux2_klein_base_9b_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_base_9b_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_9b_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Generate the 50 ImgEdit outputs on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_base_9b_edit --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_base_9b_edit --phase generate
```

Share or copy `outputs/flux2_klein_base_9b_edit/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_base_9b_edit --phase score --a100-judge
```

The accepted C500 run scored **0.764** on the same 50 samples as A100, which scored **0.770**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

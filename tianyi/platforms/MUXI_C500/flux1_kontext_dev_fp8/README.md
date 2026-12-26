# 6chan FLUX.1 Kontext Dev FP8 on MetaX C500

This FLUX.1 Kontext release edits a reference image from a text instruction. The shared A100 workflow stores the denoiser in FP8 and samples in BF16 with 20 Euler steps, the `simple` schedule, FLUX guidance 2.5 and CPU-seeded noise. C500 uses ComfyUI's eager backend. The first run downloads the [FP8 checkpoint](https://huggingface.co/6chan/flux1-kontext-dev-fp8/tree/0f93f8921068e0136987d3e5dae1cd7fee2753d8) and the [base text encoders and VAE](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/flux1_kontext_dev_fp8/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux1_kontext_dev_fp8/run.sh \
  --image /workspace/tianyi/models/flux1_kontext_dev_fp8/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Generate the 50 ImgEdit outputs on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux1_kontext_dev_fp8 --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux1_kontext_dev_fp8 --phase generate
```

Share or copy `outputs/flux1_kontext_dev_fp8/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux1_kontext_dev_fp8 --phase score --a100-judge
```

The accepted C500 run scored **0.750** on the same 50 samples as A100, which scored **0.746**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

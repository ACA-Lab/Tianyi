# FLUX.2 Klein 9B FP8 on MetaX C500

FLUX.2 Klein 9B FP8 edits a reference image from a text instruction. The shared ComfyUI graph scales the source to approximately one megapixel while keeping its aspect ratio. It uses the published FP8 weights, four Euler steps with Flux2Scheduler, CFG 1, and CPU-seeded noise. The launcher downloads the checkpoint, text encoder, and decoder on first use. [Checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8/tree/902d9d510b51533e07729f19211414a3648b77d2) · [Text encoder](https://huggingface.co/Comfy-Org/flux2-klein-9b/tree/1138ce884c8e977cdacacbe779784fec4426bb3f) · [Decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/a3efc24f613ef42d9428af62fdbd6f5fd8856c4a)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/flux2_klein_9b_fp8_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_9b_fp8_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_fp8_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/flux2-klein-9b-fp8.png
```

## Evaluation

The evaluator uses the 50 fixed ImgEdit inputs and the authors' Judge. In the paired acceptance run, the same A100 Judge scored C500 outputs **0.766** and A100 outputs **0.790**. [ImgEdit data and evaluation](../../../../evaluation/imgedit/README.md)

Generate the 50 ImgEdit outputs on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_9b_fp8_edit --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_9b_fp8_edit --phase generate
```

Share or copy `outputs/flux2_klein_9b_fp8_edit/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_9b_fp8_edit --phase score --a100-judge
```

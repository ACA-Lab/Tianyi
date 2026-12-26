# FLUX.2 Klein Base 4B FP8 on MetaX C500

[FLUX.2 Klein Base 4B FP8](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4b-fp8/tree/103db268c10d4d3921101b46057671f9ac460da6) edits one RGB image from a text instruction.
The shared loader restores each FP8 weight with its own scale in FP32 and
runs the transformer in BF16 with CPU offload and VAE tiling.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to your assigned render node. For gated downloads,
export `HF_TOKEN` with access to the checkpoint and the
[base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d).

Example input · [castle.jpg](../../../models/flux2_klein_base_4b_fp8_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_base_4b_fp8_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_4b_fp8_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

The model generates a 1024 × 1024 image in 50 steps with guidance 4.
The random generator runs on the C500.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits with seeds
42–91. The normalized score was **0.706** on C500 and **0.718** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_base_4b_fp8_edit
```

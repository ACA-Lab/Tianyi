# Unsloth FLUX.2 Klein Base 4B GGUF on MetaX C500

This Q4_K_M model edits a reference image from a text instruction. The shared A100 workflow uses one-megapixel reference conditioning, the Flux2 schedule, 50 Euler steps and guidance 4. C500 uses BF16 for the denoiser and preserves the dimensions selected by the workflow. [Published checkpoint](https://huggingface.co/unsloth/FLUX.2-klein-base-4B-GGUF/tree/5fd6513800b1f13016fab83600b392a35f29d56d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

Example input · [castle.jpg](../../../models/unsloth_flux2_klein_base_4b_gguf/castle.jpg)

```sh
tianyi/platforms/MUXI_C500/unsloth_flux2_klein_base_4b_gguf/run.sh \
  --image /workspace/tianyi/models/unsloth_flux2_klein_base_4b_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/klein-edit.png
```

The [ImgEdit evaluation](../../../../evaluation/imgedit/README.md) uses the same 50 reference images, instructions, seeds and scoring rubric as A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model unsloth_flux2_klein_base_4b_gguf
```

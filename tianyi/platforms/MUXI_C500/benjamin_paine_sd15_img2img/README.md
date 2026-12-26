# Benjamin Paine SD 1.5 image-to-image on MetaX C500

[Benjamin Paine SD 1.5](https://huggingface.co/benjamin-paine/stable-diffusion-v1-5)
edits an image from a text instruction. The C500 launcher uses the
[A100 settings](../../../models/benjamin_paine_sd15_img2img/config.json) and keeps
the original safety checker enabled. It matches the A100 random draws for
the VAE and diffusion noise.

## Inference

Request access on Hugging Face and set `HF_TOKEN` for the approved account.
Follow the [C500 setup](../README.md#setup) and the [one-time A100 table export](../pyramid_flow_sd3/README.md#inference).
Place `a100-trig.npz` in `outputs/`.

Example input · [castle.jpg](../../../models/benjamin_paine_sd15_img2img/castle.jpg)

```bash
tianyi/platforms/MUXI_C500/benjamin_paine_sd15_img2img/run.sh \
  --image /workspace/tianyi/models/benjamin_paine_sd15_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/watercolor.png
```

The pipeline resizes the image to 768 × 512 and uses FP16, 50 requested
PNDM steps, strength 0.75 and guidance 7.5.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits with
seeds 42–91. The normalized Judge score was 0.500 on C500 and 0.506 on A100.

```bash
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model benjamin_paine_sd15_img2img
```

# Stable Diffusion 3 Medium image-to-image on MLU590

[SD3 Medium](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers) edits a source image from a text prompt. Accept the model license on Hugging Face and sign in with an account that has access. The [shared loader](../../../models/sd3_medium_img2img/infer.py) downloads the pinned revision and loads the transformer, VAE, two CLIP encoders and T5 in FP16.

## Inference

Prepare the [shared A100 noise tables](../chronoedit_14b/README.md#inference) once. Both platforms resize it to 1024 × 1024, use guidance 7.5 and start at strength 0.95. That leaves 48 denoising steps on the 50-step schedule.

Example input · [castle.jpg](../../../models/sd3_medium_img2img/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/sd3_medium_img2img/run.sh \
  --image /workspace/tianyi/models/sd3_medium_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Generate the 50 [ImgEdit](../../../../evaluation/imgedit/README.md) edits on MLU590.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model sd3_medium_img2img
```

Share the output directory with the A100 host or copy it there. The evaluator prints the command to run on that host.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/sd3_medium_img2img/imgedit50-mlu590" \
  scripts/run_a100.sh a100-cu124-imgedit-eval python -m evaluation.imgedit._judge
```

The same A100 judge scored the A100 edits at 0.474 and the MLU590 edits at 0.478.

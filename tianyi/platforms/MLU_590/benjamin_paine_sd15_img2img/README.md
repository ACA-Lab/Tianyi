# Benjamin Paine SD 1.5 image-to-image on MLU590

Benjamin Paine’s [SD 1.5 checkpoint](https://huggingface.co/benjamin-paine/stable-diffusion-v1-5/tree/3ae886b8ac1eb511e51629a7551839d68ea5398a) edits a photo from a text prompt. Accept the model terms on Hugging Face and run `hf auth login` on the host before the first download.

## Inference

Example input · [castle.jpg](../../../models/benjamin_paine_sd15_img2img/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/benjamin_paine_sd15_img2img/run.sh \
  --image /workspace/tianyi/models/benjamin_paine_sd15_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/paine.png
```

The pipeline resizes the photo to 768 × 512. With strength 0.75 and guidance 7.5, the archived run made 38 PNDM updates from the 50 requested steps. Keep `num_inference_steps` at 50 to reproduce it.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model benjamin_paine_sd15_img2img
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the same 50 images, instructions and seeds (42–91) as the [A100 run](../../../models/benjamin_paine_sd15_img2img/README.md). Both pipelines run in FP16. The normalized Judge scores were **0.482** on MLU590 and **0.506** on A100.

Results go to `outputs/benjamin_paine_sd15_img2img/imgedit50-mlu590/metrics.json`.

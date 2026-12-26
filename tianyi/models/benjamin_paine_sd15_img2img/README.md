# Benjamin Paine SD 1.5 image-to-image

Before the first download, request access to the model on Hugging Face and run `hf auth login` on the host with the account that has access. The launcher mounts that account’s Hugging Face cache. [Model access](https://huggingface.co/benjamin-paine/stable-diffusion-v1-5)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/benjamin_paine_sd15_img2img/run.sh \
  --image /workspace/tianyi/models/benjamin_paine_sd15_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model benjamin_paine_sd15_img2img
```

The A100 runner loads the pinned Diffusers pipeline, including its PNDM scheduler and original safety checker. It resizes each source to 768 × 512 and runs FP16 image-to-image sampling with 50 requested steps, strength 0.75, CFG 7.5 and the fixture's CUDA seed. [Model revision](https://huggingface.co/benjamin-paine/stable-diffusion-v1-5/tree/3ae886b8ac1eb511e51629a7551839d68ea5398a)

Archived run `M000200-edit-01` generated and scored all 50 images. The ImgEdit Judge mean was **2.53/5 (0.506)**. Fifteen responses violated the rubric's ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)

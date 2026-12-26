# Stable Diffusion v1.5 image-to-image

The single-A100 run used the AI-ModelScope EMA-only checkpoint and its original YAML, Stable Diffusion v1.5 pipeline configuration, and the original run's FLUX.1-dev CLIP-L encoder and tokenizer. The model resizes each source to 512 × 512, runs the FP16 Diffusers image-to-image pipeline with PNDM, 20 requested steps, strength 0.75 and CFG 7.5, and uses the fixture's CUDA seed. The launcher automatically downloads the pinned components. [Checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318) · [CLIP components](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560) · [Diffusers configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/stable_diffusion_v1_5_img2img/run.sh \
  --image /workspace/tianyi/models/stable_diffusion_v1_5_img2img/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model stable_diffusion_v1_5_img2img
```

The archived A100 run `M000044-edit-05` generated and scored all 50 images. The ImgEdit Judge mean was **2.32/5 (0.464)**. Twelve responses violated the rubric's ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)

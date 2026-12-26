# Flux2-Klein-9B-True-V1 on MLU590

True V1 is a fine-tuned FLUX.2 Klein 9B checkpoint for image generation and editing. This runner uses the BF16 ComfyUI edit workflow with Euler, the simple schedule, 25 steps and CFG 1. It fetches the transformer, Qwen encoder and FLUX.2 VAE from fixed Hugging Face revisions. [Author workflow](https://huggingface.co/wikeeyang/Flux2-Klein-9B-True-V1)

Example input · [castle.jpg](../../../models/flux2_klein_9b_true_v1/castle.jpg)

```bash
tianyi/platforms/MLU_590/flux2_klein_9b_true_v1/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_true_v1/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

ImgEdit downloads the 50 reference images and scores the edited results with the same benchmark instructions used on A100. [ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_9b_true_v1
```

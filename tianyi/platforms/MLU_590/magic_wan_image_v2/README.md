# Magic Wan Image V2 on MLU590

Magic Wan Image V2 uses Wan to generate still images from text. The runner downloads the pinned FP8 checkpoint, UMT5 text encoder, and Wan VAE from Hugging Face. ComfyUI loads the denoiser in FP16 and runs it with the BF16 VAE on MLU590. UMT5 runs on CPU as specified by the workflow. [Model card](https://huggingface.co/wikeeyang/Magic-Wan-Image-V2)

```sh
bash tianyi/platforms/MLU_590/magic_wan_image_v2/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/magic-wan.png
```

Both platforms use 768 × 768 images, 30 Euler steps, the beta scheduler, and CFG 3. The archived 100-prompt GenEval scores were **0.88125** on MLU590 and **0.88750** on A100. [Evaluation protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model magic_wan_image_v2
```

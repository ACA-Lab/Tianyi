# 7th Test on MLU590

[7th Test](https://huggingface.co/syaimu/7th_test/tree/8ad38905b6e2a7b9aea080ff04548ab96dd859dd)
is a Stable Diffusion checkpoint for anime illustrations. The first run
downloads the Diffusers weights from Hugging Face.

## Inference

From the repository root, use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

```bash
bash tianyi/platforms/MLU_590/seventh_test/run.sh \
    --prompt 'a mountain railway at sunset, anime landscape, warm colors' \
    --seed 42 --output /outputs/railway.png
```

Both platforms use the [same settings](../../../models/seventh_test/config.json)
for 512 × 512 images. The author recommends DPM++ 2M Karras, 25 steps
and guidance 7. The negative prompt weights are 1.4 for `worst quality`
and `low quality`, and 1.1 for `monochrome`. A CPU generator supplies the
initial noise. MLU590 runs the text encoder and UNet in FP16 and decodes
the image in FP32.

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model seventh_test
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. MLU590 scored **0.73125**, the mean of 77/80 correct
single-object prompts and 10/20 correct two-object prompts. The same
configuration scored **0.76875** on A100.

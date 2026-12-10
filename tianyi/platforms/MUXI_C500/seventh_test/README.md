# 7th Test on MetaX C500

7th Test is a Stable Diffusion checkpoint for text-to-image generation.
C500 uses the A100 loader with FP16 UNet and CLIP, and FP32 VAE decoding.
Both platforms use 512 × 512 output, 50 DDIM steps, and guidance 7.5.
[Published checkpoint](https://huggingface.co/syaimu/7th_test/tree/8ad38905b6e2a7b9aea080ff04548ab96dd859dd)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/seventh_test/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/seventh_test/bench.png
```

## Evaluation

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.69375** and A100 scored **0.71875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seventh_test
```

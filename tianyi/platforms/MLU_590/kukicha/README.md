# Kukicha on MLU590

[Kukicha](https://huggingface.co/Aotsuyu/Kukicha/tree/a7506e143e5908e051c8def040c153f47924a862) is an SD 1.5 text-to-image checkpoint. The [A100 configuration](../../../models/kukicha/config.json) pairs HoloKukiv2.2 with its own VAE and a separate CLIP text encoder. It generates 512 × 512 images in 20 DDIM steps with guidance 7.5 and eta 0.

## Inference

Run from the repository root in the shared MLU590 image. The loader downloads the checkpoint, SD 1.5 YAML and CLIP files from Hugging Face. Initial noise uses the [shared A100 tables](../chronoedit_14b/README.md#inference). On MLU the UNet rounds each convolution to FP16 before adding its bias.

```sh
bash tianyi/platforms/MLU_590/kukicha/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/kukicha/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts with seeds 42–141. The CPU detector returned the same verdict on every pair of images. Both platforms scored **0.61875**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model kukicha
```

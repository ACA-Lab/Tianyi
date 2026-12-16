# Dreambox Mix on MLU590

[Dreambox Mix](https://huggingface.co/rim0/dreambox-mix/tree/078e5ce98f6267c895e37673d31579bec7721a8f) is an SD 1.5 text-to-image model. Both platforms load the CLIP, UNet and VAE weights from `dreamboxMix-O-fp16.ckpt`. The first run downloads the checkpoint, configuration files and tokenizer from Hugging Face.

## Inference

Run from the repository root with the shared MLU590 image. The [A100 noise tables](../chronoedit_14b/README.md#inference) reproduce the initial latents from the seed. The [shared configuration](../../../models/dreambox_mix/config.json) uses FP16, 20 PNDM steps and guidance 7.5 at 512 × 512.

```sh
bash tianyi/platforms/MLU_590/dreambox_mix/run.sh \
    --prompt 'a bench beside a lake' --seed 42 --output /outputs/dreambox_mix/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dreambox_mix
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141. The archived A100 detector scored **0.59375** on MLU590 images and **0.56875** on A100 images. The command above runs the detector on MLU590.

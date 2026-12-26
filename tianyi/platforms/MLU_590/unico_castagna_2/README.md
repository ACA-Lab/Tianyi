# Unico Castagna 2.0 on MLU590

[Unico Castagna 2.0](https://huggingface.co/Cinnamomo/unico/tree/ad38205c42728b92db3ff3771b9bf104aae87034) is a Stable Diffusion 1.5 checkpoint for illustration. The launcher downloads the pinned single-file checkpoint and SD 1.5 configuration from Hugging Face. It uses the A100 settings of FP16, 512 × 512 output, 50 PNDM steps, guidance 7.5 and CPU-seeded noise.

## Inference

```sh
bash tianyi/platforms/MLU_590/unico_castagna_2/run.sh --prompt 'an illustration of a hillside village at dusk' --seed 42 --output /outputs/village.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model unico_castagna_2
```

Both platforms scored 0.74375 on the 100-prompt GenEval run.

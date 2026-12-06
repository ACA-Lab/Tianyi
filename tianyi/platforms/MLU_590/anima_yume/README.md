# AnimaYume v0.2 on MLU590

AnimaYume is an anime text-to-image model based on Anima. ComfyUI 0.37 runs the diffusion model, Qwen text encoder, and VAE on MLU590. The workflow generates 512 × 512 images with 25 ER-SDE steps, the simple scheduler, and guidance 4.0. [Weights](https://huggingface.co/duongve/AnimaYume/tree/b47fb651c5bc258e55795531a9d61daf90311f58)

## Inference

The shared MLU590 image downloads the three checkpoint files from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/anima_yume/run.sh \
  --prompt 'a train at a snowy station' --seed 42 --output /outputs/anima_yume/train.png
```

## Evaluation

The evaluator generates images for the first 100 GenEval prompts on MLU590 and scores them on CPU. The archived MLU run scored **0.75**, with 76/80 single-object and 11/20 two-object images correct.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model anima_yume
```

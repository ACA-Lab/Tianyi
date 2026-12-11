# AbsoluteReality on MLU590

[AbsoluteReality](https://huggingface.co/Lykon/AbsoluteReality/tree/df7c3efce8f54d02cf73a21fcecd908a0fde2898) is a photorealistic Stable Diffusion 1.5 checkpoint. The launcher downloads the pinned Diffusers snapshot from Hugging Face. Both platforms use FP16, 512 × 512 output, 50 requested PNDM steps, guidance 7.5 and CPU-seeded noise.

## Inference

```sh
bash tianyi/platforms/MLU_590/absolute_reality/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model absolute_reality
```

Both platforms scored 0.85000 over the 100 archived GenEval prompts.

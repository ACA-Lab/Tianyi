# TrinArt Characters on Ascend 910B

Generate a 512 × 512 image with [TrinArt Characters](https://huggingface.co/naclbit/trinart_characters_19.2m_stable_diffusion_v1) using an empty negative prompt and FP32 attention scores.

```bash
bash tianyi/platforms/Ascend_910B/trinart_characters/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/trinart_characters/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model trinart_characters
```

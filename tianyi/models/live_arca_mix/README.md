# LiveArcaMix

LiveArcaMix is a Stable Diffusion 1.5 text-to-image checkpoint. The A100 run uses float16, the DDIM scheduler, 512 × 512 images, 50 steps and guidance scale 7.5. The fixed model revisions and sampling settings are in [config.json](config.json). [Model card](https://huggingface.co/0RisingStar0/LiveArcaMix)

```bash
bash tianyi/models/live_arca_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/live_arca_mix/bench.png
```

Run from the repository root. The launcher builds the Python 3.10 A100 inference image on first use. Model files download from Hugging Face and are cached across runs. PyTorch loads the checkpoint with its restricted weights loader and the NumPy scalar types required by its metadata.

The archived GenEval run scored **0.60000** on 100 images, with 72/80 single-object and 6/20 two-object prompts correct. Run the full protocol with `python3 evaluation/geneval/evaluate.py --model live_arca_mix`. [Evaluation script](../../../evaluation/geneval/evaluate.py)

# PixArt-Sigma 900M on MetaX C500

[PixArt-Sigma 900M](https://huggingface.co/dataautogpt3/PixArt-Sigma-900M) generates images from text with a diffusion transformer. The C500 launcher enables MACA's A100 random number mode for generation and runs the [A100 inference code](../../../models/pixart_sigma_900m/infer.py) in FP16. It uses 20 DPM-Solver++ steps and guidance 4.5 at 1024 × 1024.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and [select a C500](../README.md#setup). The first run downloads the [pinned weights](https://huggingface.co/dataautogpt3/PixArt-Sigma-900M/tree/5f5f6c8a07e357a9d5516daf555849257021e30b) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/pixart_sigma_900m/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

The image is saved to `outputs/bench.png` by default.

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixart_sigma_900m
```

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#pixart-sigma-900m-on-metax-c500) generates and scores one image per prompt for the first 100 prompts.

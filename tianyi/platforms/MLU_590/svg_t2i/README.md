# SVG-T2I on MLU590

Kling's stage-four T274M checkpoint generates 1024 × 1024 images from text.
The preset uses BF16, DPM with 50 steps, time shift 10 and CFG 4. The launcher
downloads the [SVG-T2I weights](https://huggingface.co/KlingTeam/SVG-T2I/tree/5ed7d0d575dc4368bbc60abe361591a252ef493b),
the DINOv3 encoder and Gemma 2. Accept the
[Gemma 2 terms](https://huggingface.co/google/gemma-2-2b) and authenticate with
Hugging Face before running.

```sh
tianyi/platforms/MLU_590/svg_t2i/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The GenEval entry uses the first 100 evaluation prompts and the published
Mask2Former detector.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model svg_t2i
```

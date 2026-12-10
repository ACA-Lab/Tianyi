# Stable Diffusion 3.5 Large Canny ControlNet

Generate a 512 × 512 image from a prompt and Canny edges on one A100 with Stability AI's native Euler sampler. Request access to both Hugging Face repositories and sign in before running. [Base model](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) · [Canny ControlNet](https://huggingface.co/stabilityai/stable-diffusion-3.5-controlnets) · [Generation settings](config.json)

Example input · [bench.jpg](bench.jpg)

```bash
bash tianyi/models/sd35_large_canny/run.sh --image /workspace/tianyi/models/sd35_large_canny/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model sd35_large_canny
```

The archived **0.69375** is the mean GenEval category accuracy across 80 single-object prompts and 20 two-object prompts. Canny uses thresholds 100 and 200 on the resized [matched COCO references](../../../evaluation/geneval/coco_val2014.jsonl). The score covers the Canny variant and may reflect known object layouts from the reference images. COCO overlap with training data is unknown.

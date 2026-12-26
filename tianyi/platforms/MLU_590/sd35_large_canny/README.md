# SD3.5 Large Canny on MLU590

[Stability AI's ControlNet](https://huggingface.co/stabilityai/stable-diffusion-3.5-controlnets) uses the edges of a reference photo to guide [SD3.5 Large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large). It resizes the photo to 512 × 512 and applies Canny thresholds 100 and 200. The [shared configuration](../../../models/sd35_large_canny/config.json) uses 30 Euler steps, CFG 3.5 and shift 3.

## Inference

Accept both model licenses on Hugging Face and set `HF_TOKEN`. The first run downloads the weights and tokenizers.

Example input · [bench.jpg](../../../models/sd35_large_canny/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/sd35_large_canny/run.sh \
  --image /workspace/tianyi/models/sd35_large_canny/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## GenEval

Batch inference uses the shared A100 trigonometric tables. If the cache is empty, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with PyTorch 2.6 and CUDA 12.4. Mount the same `HF_HOME` on MLU590.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sd35_large_canny
```

The evaluator uses [100 matched COCO references](../../../../evaluation/geneval/coco_val2014.jsonl) in four groups of 25, with seeds 42–141. The encoder samples before the denoiser sets its seed, so the first image of each group can vary. All 100 images count toward the CPU GenEval score. MLU590 scored **0.71875** and A100 scored **0.69375**.

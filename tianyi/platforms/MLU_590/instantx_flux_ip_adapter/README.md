# InstantX FLUX.1-dev IP-Adapter on MLU590

[InstantX](https://huggingface.co/InstantX/FLUX.1-dev-IP-Adapter) uses SigLIP to turn a reference image into 128 style tokens. FLUX.1-dev generates a 512 × 768 image in 12 steps with guidance 3.5 and adapter scale 0.7. The BF16 networks run on MLU590. The single-stream blocks use the shared CPU kernel for their conditioning vectors.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and copy `tianyi/a100-sincos` into the MLU host's `HF_HOME`. The loader fetches [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter and SigLIP weights from Hugging Face.

Example input · [bench.jpg](../../../models/instantx_flux_ip_adapter/bench.jpg)

```bash
bash tianyi/platforms/MLU_590/instantx_flux_ip_adapter/run.sh \
  --image /workspace/tianyi/models/instantx_flux_ip_adapter/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## GenEval

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model instantx_flux_ip_adapter
```

The evaluator uses the author's mosaic reference for the first 100 prompts and scores the images on CPU. Both platforms passed 15 of 80 single-object prompts and 1 of 20 two-object prompts. The mean of the two category scores is 0.11875.

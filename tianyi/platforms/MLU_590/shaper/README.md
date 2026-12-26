# ShapeR on MLU590

[ShapeR](https://github.com/facebookresearch/ShapeR) reconstructs a mesh from camera views, a point cloud and a caption. The point encoder runs sparse convolutions in PyTorch on MLU590. The denoiser and mesh decoder use BF16.

## Inference

Run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. The MLU sampler uses these tables to reproduce the FP32 noise for seed 613.

Build the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) and put a trusted, preprocessed ShapeR sample in `outputs/object.pkl`. The launcher downloads [ShapeR](https://huggingface.co/facebook/ShapeR) and [T5](https://huggingface.co/google/t5-v1_1-xl) from Hugging Face and the CLIP text encoder from [ModelScope](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).

```bash
bash tianyi/platforms/MLU_590/shaper/run.sh --input /outputs/object.pkl --output-dir /outputs/shaper
```

## Evaluation

The evaluator uses the lemon scene from [ShapeR-Evaluation](https://huggingface.co/datasets/facebook/ShapeR-Evaluation). The balance preset uses 16 views and 25 flow steps.

The scorer restores the reference scale and samples 100,000 points per surface with seed 417. It writes Chamfer-L1, normal consistency and F-score to `outputs/shaper/metrics.json`. Add `--score-only` to reuse the saved mesh.

```bash
python3 evaluation/shaper_geometry/evaluate_MLU590.py --model shaper
```

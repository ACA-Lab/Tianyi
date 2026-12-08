# Vec2Face on MLU590

[Vec2Face](https://huggingface.co/BooBooWu/Vec2Face) generates 112 × 112 portraits
from 512-dimensional identity vectors. The inference script downloads the
generator checkpoint from Hugging Face and samples a vector of length 20.

Build the shared image and run the example from the repository root. The example
uses seed 42 and writes `outputs/vec2face/0000.png`.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles/
bash tianyi/platforms/MLU_590/vec2face/run.sh
```

The Clean-FID evaluation generates 100 portraits with seeds 42–141. It uses the
same 96 2025 Commons crops as A100 and writes FID and KID to
`outputs/vec2face/clean_fid_mlu590/metrics.json`.

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model vec2face
```

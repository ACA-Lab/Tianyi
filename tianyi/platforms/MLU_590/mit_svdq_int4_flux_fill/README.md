# SVDQuant INT4 FLUX.1 Fill on MLU590

MIT HAN Lab's quantized FLUX.1 Fill edits images from a text instruction. This adapter uses a full-image mask, matching the ImgEdit evaluation.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs" tianyi/platforms/MLU_590/mit_svdq_int4_flux_fill/run.sh \
  --image /outputs/input.jpg --prompt "Turn it into a watercolor" --output /outputs/edit.png
python3 evaluation/imgedit/evaluate_MLU590.py --model mit_svdq_int4_flux_fill
```

Place the input at `outputs/input.jpg`. The launcher downloads the pinned INT4 checkpoint from Hugging Face and the matching base components from ModelScope. The evaluation runs 50 ImgEdit cases and writes the Judge scores under `outputs/mit_svdq_int4_flux_fill/imgedit50-mlu590/`.

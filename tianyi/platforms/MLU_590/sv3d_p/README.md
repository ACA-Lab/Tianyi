# SV3D_p on MLU590

SV3D_p generates a 21-frame, 576 × 576 orbital video from an RGBA image and a camera path. The script uses the original 20-step sampler with FP16 autocast and downloads the pinned Stability AI checkpoint from Hugging Face. Set `HF_TOKEN` after accepting the checkpoint license.

## Inference

The camera JSON contains 21 azimuths and 21 elevations in degrees.

Example inputs · [mug.png](../../../models/sv3d_p/mug.png) · [orbit.json](../../../models/sv3d_p/orbit.json)

```bash
bash tianyi/platforms/MLU_590/sv3d_p/run.sh \
  --image /workspace/tianyi/models/sv3d_p/mug.png \
  --camera /workspace/tianyi/models/sv3d_p/orbit.json --output-dir /outputs/orbit
```

The video is saved as `generated.mp4`.

## Evaluation

```bash
python3 evaluation/sv3d_gso15/evaluate_MLU590.py --model sv3d_p
```

The evaluator prepares the same 15 Google Scanned Objects inputs as A100 and compares four decoded frames per video with the paired reference views.

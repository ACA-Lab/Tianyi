# Vista4D

Render a reconstructed video along a target camera path and reshoot it with Vista4D. The launcher fetches the 384p Vista4D checkpoint and the Wan2.1 14B base from Hugging Face. Each generated clip contains 49 frames at 672×384. The archived route uses BF16 layerwise offload on one A100.

```bash
GPU_ID=0 tianyi/models/vista4d/run.sh \
  --metadata /outputs/dataset/metadata.csv \
  --reconstruction-dir /outputs/dataset/recon_and_seg \
  --camera-dir /outputs/dataset/cameras --output-dir /outputs
```

The metadata CSV follows the [author dataset](https://huggingface.co/datasets/Eyeline-Labs/Vista4D-Eval-Data). See the [15-clip evaluation](../../../evaluation/vista4d_camera/) for an end-to-end command.

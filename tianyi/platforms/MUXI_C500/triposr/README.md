# TripoSR on MetaX C500

TripoSR reconstructs a vertex-colored mesh from one foreground image. The launcher accepts an RGBA image with a foreground mask or an RGB image already composited onto gray. C500 uses the same model weights, FP32 inference, 8,192-point renderer chunks and 128³ marching-cubes grid as A100. [Model weights](https://huggingface.co/stabilityai/TripoSR/tree/5b521936b01fbe1890f6f9baed0254ab6351c04a) · [Author source](https://github.com/VAST-AI-Research/TripoSR/tree/107cefdc244c39106fa830359024f6a2f1c78871)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads TripoSR and its DINO configuration from Hugging Face.

Example input · [mug.png](../../../models/triposr/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/triposr/run.sh \
  --image /workspace/tianyi/models/triposr/mug.png --output /outputs/mesh.obj
```

## Evaluation

```sh
python3 evaluation/gso_triposr/evaluate_MUXIC500.py --model triposr
```

The Google Scanned Objects evaluator generates 50 meshes and scores the 44 with verified reference transforms. The mean squared Chamfer distance was **0.00700333** on C500 and **0.00699985** on A100. [Evaluation](../../../../evaluation/gso_triposr)

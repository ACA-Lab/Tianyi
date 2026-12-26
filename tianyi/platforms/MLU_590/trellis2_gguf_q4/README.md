# TRELLIS.2 GGUF Q4 on MLU590

[TRELLIS.2](https://huggingface.co/ilintar/trellis2-gguf/tree/a57397bd3d351599d9729fc144b3f87c3f87d65b/q4) reconstructs a textured mesh from one RGB image. The MLU backend runs the [trellis.cpp](https://github.com/pwilkin/trellis.cpp/tree/c0bed38c1578f7e36e3e50c8ff1e38fa0d47583f) graph with Q4 weights, including background removal and mesh simplification. It uses 12 steps for each of the three flow stages and sets geometry and texture resolution to 512.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) with the Cambricon development tools. The first run downloads the Q4 files from Hugging Face.

Example input · [mug.png](../../../models/trellis2_gguf_q4/mug.png)

```sh
bash tianyi/platforms/MLU_590/trellis2_gguf_q4/run.sh \
  --image /workspace/tianyi/models/trellis2_gguf_q4/mug.png \
  --output /outputs/trellis2.glb --seed 42
```

## Evaluation

```sh
python3 evaluation/gso_trellis2_gguf/evaluate_MLU590.py --model trellis2_gguf_q4
```

The evaluation downloads the Google Scanned Objects render archive and the [tableware mesh](https://fuel.gazebosim.org/1.0/GoogleResearch/models/TABLEWARE_SET/1/files/meshes/model.obj). It reconstructs this one object at seed 42. The shared CPU scorer samples 20,000 points per mesh, normalizes the bounding boxes and runs up to 20 rigid ICP iterations. Lower symmetric Chamfer-L1 means closer surfaces. Training overlap is unknown.

Find `metrics.json` and the generated mesh under `outputs/trellis2_gguf_q4/gso1/`. The 512 texture setting produces a 1024 × 1024 atlas for this fixture. The [native build](../../../../dockerfiles/trellis_gguf_MLU590/) includes the MIT licenses for trellis.cpp by Piotr Wilkin and [ggml](https://github.com/pwilkin/ggml/tree/f8697b33795db2ee6a2569b40853ca6aaa69f9b9) by the ggml authors.

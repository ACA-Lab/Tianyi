# TRELLIS.2 GGUF Q4

Reconstruct a textured GLB from one image on one A100. The CUDA build of trellis.cpp uses the published Q4 GGUF files, 512 geometry and texture resolution, and 12 flow steps. The first run downloads the weights from Hugging Face. [trellis.cpp](https://github.com/pwilkin/trellis.cpp/tree/c0bed38c1578f7e36e3e50c8ff1e38fa0d47583f) · [Weights](https://huggingface.co/ilintar/trellis2-gguf/tree/a57397bd3d351599d9729fc144b3f87c3f87d65b/q4)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/trellis2_gguf_q4/run.sh \
  --image /workspace/tianyi/models/trellis2_gguf_q4/mug.png --output /outputs/trellis2_q4.glb
```

The archived [GSO tableware evaluation](../../../evaluation/gso_trellis2_gguf/) scored **0.24432708637682524** symmetric surface Chamfer-L1.

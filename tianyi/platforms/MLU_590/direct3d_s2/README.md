# Direct3D-S2 v1.1 on MLU590

[Direct3D-S2](https://huggingface.co/wushuang98/Direct3D-S2) builds a 3D mesh from a single cutout. The first stage locates the object on a coarse grid. The second refines its surface at 512 resolution and exports a PLY file.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) and prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the model from Hugging Face and the DINOv2 encoder weights from Meta.

Example input · [mug.png](../../../models/direct3d_s2/mug.png)

```sh
bash tianyi/platforms/MLU_590/direct3d_s2/run.sh \
  --image /workspace/tianyi/models/direct3d_s2/mug.png --seed 42 \
  --output /outputs/shape.ply
```

Both stages use guidance 7. The [sampling settings](../../../models/direct3d_s2/config.json) specify 12 dense steps, 8 sparse steps and no remeshing. Sparse attention and convolution run on the MLU. Downsampling uses FP64 on the CPU.

## Evaluation

```sh
python3 evaluation/hy3d_test_object/evaluate_MLU590.py --model direct3d_s2
```

The [HY3D-Bench test](../../../../evaluation/hy3d_test_object/) pairs the front view of one object with its watertight mesh. It samples 20,000 points per surface, aligns the two point sets and writes Chamfer-L1 to `outputs/direct3d_s2/hy3d-test-object-mlu590/metrics.json`.

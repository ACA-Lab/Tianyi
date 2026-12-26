# TRELLIS.2-4B on MLU590

TRELLIS.2-4B reconstructs a 3D object from an RGB image and saves its native O-Voxel geometry.

Example input · [mug.png](../../../models/trellis2_4b/mug.png)

~~~sh
tianyi/platforms/MLU_590/trellis2_4b/run.sh \
  --image /workspace/tianyi/models/trellis2_4b/mug.png --output /outputs/geometry.npz
~~~

## Evaluation

~~~sh
python3 evaluation/gso_ovoxel/evaluate_MLU590.py --model trellis2_4b
~~~

The evaluation compares native mesh vertices with the GSO tableware scan using Chamfer-L1 after ICP.

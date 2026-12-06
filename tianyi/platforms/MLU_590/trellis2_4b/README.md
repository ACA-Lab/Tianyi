# TRELLIS.2-4B on MLU590

TRELLIS.2-4B reconstructs a 3D object from an RGB image and saves its native O-Voxel geometry.

~~~sh
tianyi/platforms/MLU_590/trellis2_4b/run.sh \
  --image /outputs/object.png --output /outputs/geometry.npz
python3 evaluation/gso_ovoxel/evaluate_MLU590.py --model trellis2_4b
~~~

The evaluation compares native mesh vertices with the GSO tableware scan using Chamfer-L1 after ICP.

Place the input at `outputs/object.png`.

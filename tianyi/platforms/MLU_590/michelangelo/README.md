# Michelangelo Image ASLDM on MLU590

Michelangelo reconstructs a 3D surface mesh from an image.

Example input · [mug.png](../../../models/michelangelo/mug.png)

~~~sh
tianyi/platforms/MLU_590/michelangelo/run.sh \
  --image /workspace/tianyi/models/michelangelo/mug.png --output /outputs/shape.ply
~~~

## Evaluation

~~~sh
python3 evaluation/hy3d_test_object/evaluate_MLU590.py --model michelangelo
~~~

The evaluation compares the predicted mesh against the fixed HY3D test object.

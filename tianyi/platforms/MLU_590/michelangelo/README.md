# Michelangelo Image ASLDM on MLU590

Michelangelo reconstructs a 3D surface mesh from an image.

~~~sh
tianyi/platforms/MLU_590/michelangelo/run.sh \
  --image /outputs/input.png --output /outputs/shape.ply
python3 evaluation/hy3d_test_object/evaluate_MLU590.py --model michelangelo
~~~

The evaluation compares the predicted mesh against the fixed HY3D test object.

Place the input at `outputs/input.png`.

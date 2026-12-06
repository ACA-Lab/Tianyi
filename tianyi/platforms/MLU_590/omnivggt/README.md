# OmniVGGT on MLU590

OmniVGGT predicts depth from multiple views of a scene.

~~~sh
tianyi/platforms/MLU_590/omnivggt/run.sh \
  --images /outputs/first.png /outputs/second.png --output /outputs/depths.npz
python3 evaluation/eth3d_scene_depth/evaluate_MLU590.py --model omnivggt
~~~

The evaluation compares the predicted depth with the paired ETH3D reference.

Place the two views under `outputs/`.

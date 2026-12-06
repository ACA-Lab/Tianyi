# TRELLIS Text Large on MLU590

The Large text-conditioned TRELLIS checkpoint generates 3D meshes from prompts.

~~~sh
tianyi/platforms/MLU_590/trellis_text_large/run.sh \
  --prompt "lamp" --seed 42 --output /outputs/lamp.obj
python3 evaluation/gso_trellis_text/evaluate_MLU590.py --model trellis_text_large
~~~

The evaluation generates a lamp and a table toy, then compares them to public GSO scans with Chamfer-L1.

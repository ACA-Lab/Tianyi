# TRELLIS Text Base on MLU590

The Base text-conditioned TRELLIS checkpoint generates 3D meshes from prompts.

~~~sh
tianyi/platforms/MLU_590/trellis_text_base/run.sh \
  --prompt "lamp" --seed 42 --output /outputs/lamp.obj
python3 evaluation/gso_trellis_text/evaluate_MLU590.py --model trellis_text_base
~~~

The evaluation generates a lamp and a table toy, then compares them to public GSO scans with Chamfer-L1.

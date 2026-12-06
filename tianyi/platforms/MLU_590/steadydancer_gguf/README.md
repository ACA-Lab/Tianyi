# SteadyDancer Q6_K on MLU590

SteadyDancer animates a reference portrait using a pose video. This adapter runs the Q6_K GGUF checkpoint through ComfyUI.

Place `reference.png` and `pose.mp4` in `outputs/`. Save the request as `outputs/requests.jsonl` with one JSON object per line.

~~~json
{"image":"/outputs/reference.png","pose":"/outputs/pose.mp4","prompt":"A person dancing","frames":81,"seed":42,"output":"/outputs/dance.mp4"}
~~~

~~~sh
tianyi/platforms/MLU_590/steadydancer_gguf/run.sh --requests /outputs/requests.jsonl
python3 evaluation/steadydancer_xdance/evaluate_MLU590.py --model steadydancer_gguf
~~~

The evaluation generates and scores 15 reference and pose pairs from X-Dance.

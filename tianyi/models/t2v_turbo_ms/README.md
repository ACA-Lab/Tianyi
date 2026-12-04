# T2V-Turbo MS

The A100 run used the FP16 ModelScope 1.7B checkpoint with the author's distilled LoRA. The four-step sampler produces 16 frames at 256 × 256 and 8 fps. [Author code](https://github.com/Ji4chenLi/t2v-turbo/tree/eaae323f10d136796a33e8f5304ed50e40def570) · [Checkpoints and settings](config.json)

~~~bash
bash tianyi/models/t2v_turbo_ms/run.sh --prompt 'A river reflects the sunrise' \
    --output /outputs/generated.mp4
python3 evaluation/vbench_t2v/evaluate.py --model t2v_turbo_ms
~~~

The archived score is **0.674767** on the frozen 15-prompt, 16-dimension VBench run.

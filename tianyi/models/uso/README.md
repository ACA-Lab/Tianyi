# USO

USO uses its rank-128 subject adapter on FLUX.1-dev with CPU offload on one A100. The archived setting uses 512 × 512 outputs, 25 steps and guidance 4. The launcher downloads the author’s `identity1.jpg` reference and uses it for each prompt. [Adapter](https://huggingface.co/bytedance-research/USO/tree/18feb32b915cd0c577eb43fbcaf28a593bb629f5) · [Author reference](https://github.com/bytedance/USO/blob/6587514aa3adf8e8f46e5f7e804239651d30b32d/assets/gradio_examples/identity1.jpg)

```sh
bash tianyi/models/uso/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

All 100 GenEval prompts used the same portrait. The approved A100 rerun scored **0.91875** (79/80 single-object and 17/20 two-object images). The original archive scored 0.0625. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model uso
```

# AIdeaLab-VideoJP on MLU590

[AIdeaLab-VideoJP](https://huggingface.co/aidealab/AIdeaLab-VideoJP/tree/3e102dbfb8c956f7c4bd5c8df1dfbcc02f3bc43f) pairs a CogVideoX transformer with the [LLM-jp 1.8B](https://huggingface.co/llm-jp/llm-jp-3-1.8b) text encoder and the [CogVideoX 2B](https://huggingface.co/zai-org/CogVideoX-2b) video decoder. Each of the 25 Euler steps uses the prompt and an empty string with guidance 2.5. The output is a two-second clip at 256 × 256 and 24 fps.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the three checkpoints pinned in the [A100 configuration](../../../models/aidealab_videojp/config.json). The MLU implementation rounds the text encoder's partial sums to BF16 at the same points as the A100.

```sh
bash tianyi/platforms/MLU_590/aidealab_videojp/run.sh \
    --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses the same 15 English prompts on both platforms. The mean across 16 dimensions was **0.386517** on MLU590 and **0.387223** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model aidealab_videojp
```

# ChronoEdit 14B Q3_K_S on MLU590

ChronoEdit turns a reference image and edit instruction into a short transition.
The ComfyUI graph uses the Q3_K_S checkpoint and samples with UniPC for 20
steps at CFG 4, shift 5 and temporal RoPE scale 7. It saves five frames at
720 × 720 as a one-second H.264 clip.
[Model weights](https://huggingface.co/QuantStack/ChronoEdit-14B-GGUF/tree/9a286c72e292ac9efa9e88c84cd1c95c11b3ec73)

## Inference

Example input · [reference.png](../../../models/chronoedit_14b_q3_k_s/reference.png)

```bash
bash tianyi/platforms/MLU_590/chronoedit_14b_q3_k_s/run.sh \
  --image /workspace/tianyi/models/chronoedit_14b_q3_k_s/reference.png \
  --prompt 'Add bubbles around the mug.' \
  --seed 42 --output /outputs/transition.mp4
```

## Evaluation

The evaluator downloads the 15 VBench-I2V image and prompt pairs and scores the
five-frame clips across ten dimensions.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model chronoedit_14b_q3_k_s
```

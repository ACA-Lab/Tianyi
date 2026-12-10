# ChronoEdit 14B Q3_K_S

Generate a five-frame transition from an image and prompt on one A100. The ComfyUI graph uses UniPC with 20 steps, CFG 4, shift 5 and temporal RoPE scale 7 at 720 × 720. It retains all five frames and encodes them at 5 fps. [Quantized checkpoint](https://huggingface.co/QuantStack/ChronoEdit-14B-GGUF/tree/9a286c72e292ac9efa9e88c84cd1c95c11b3ec73) · [Workflow](workflow.json)

Example input · [reference.png](reference.png)

```sh
tianyi/models/chronoedit_14b_q3_k_s/run.sh --image /workspace/tianyi/models/chronoedit_14b_q3_k_s/reference.png \
  --prompt "Add bubbles around the mug." --seed 42 --output /outputs/transition.mp4
```

The VBench-I2V run used 15 frozen image and prompt pairs. The archived mean across ten dimensions was **0.7628539061576916** for the one-second clips. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model chronoedit_14b_q3_k_s
```

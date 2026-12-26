# Remade Abandoned Places on MLU590

[Abandoned Places](https://huggingface.co/Remade-AI/Abandoned-Places/tree/41ba69857895f13a3f06f5874dc21ca4afb9a42b) is a LoRA for scenes of derelict buildings and empty streets. The first run downloads the adapter and [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) from Hugging Face. The two MLU590 cards split the transformer weights. T5 encodes the prompt on the CPU.

## Inference

Run from the repository root with two available cards. The sampler uses the prompt as written, with 30 DPM++ steps, guidance 6 and shift 5.

```bash
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/remade_abandoned_places/run.sh \
  --prompt 'Sunlight falls through the broken roof of an empty train station' \
  --seed 42 --output /outputs/remade_abandoned_places/sample.mp4
```

The output is a 33-frame clip at 480 × 320 and 8 fps. The [sampling settings](../../../models/remade_abandoned_places/config.json) are shared with A100.

## Evaluation

```bash
MLU_CARDS=0,1 python3 evaluation/vbench_t2v/evaluate_MLU590.py --model remade_abandoned_places
```

[VBench](../../../../evaluation/vbench_t2v/) uses 15 prompts with seeds 42–56 and reports the mean of 16 dimension scores. Clips and metrics go to `outputs/remade_abandoned_places/vbench-t2v15-mlu590/`.

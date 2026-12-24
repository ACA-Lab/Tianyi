# Ditto on MLU590

Ditto edits a video from a text instruction. The global adapter changes the
style or color across the clip while following the motion in the input.

## Inference

Build the [shared image](../../../../dockerfiles/README.md) and put a
73-frame clip at `outputs/source.mp4`. The launcher downloads
[Wan2.1-VACE-14B](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B) and the
[Ditto global adapter](https://huggingface.co/QingyanBai/Ditto_models)
from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/ditto/run.sh \
    --video /outputs/source.mp4 --prompt 'Convert the video to a watercolor style' \
    --seed 42 --output /outputs/edited.mp4
```

The MLU runs the BF16 pipeline at 832 × 480 with 50 steps, guidance 5 and
sigma shift 5. The CPU handles the double-precision position embeddings.
The output video runs at 20 fps.

## Evaluation

```bash
python3 evaluation/ivebench_ditto/evaluate_MLU590.py --model ditto
```

The evaluator downloads three [IVEBench Short](https://huggingface.co/datasets/Coraxor/IVEBench)
clips for two style edits and one color edit. It uses seeds 42, 43 and 67
and writes the videos and `metrics.json` to `outputs/ditto-ivebench/`.
The score measures frame-to-frame stability on these three clips only.
It does not measure whether the edits follow the instructions.

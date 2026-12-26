# Ditto on MetaX C500

Ditto edits a video from a text instruction. The global adapter applies a
change such as a new painting style across the whole clip.

## Inference

[Build the shared image and select one C500](../README.md#setup).
Place a 73-frame video at `outputs/source.mp4`. The first run downloads
[Wan2.1-VACE-14B](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B) and the
[global Ditto adapter](https://huggingface.co/QingyanBai/Ditto_models)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/ditto/run.sh \
  --video /outputs/source.mp4 --prompt 'Convert the video to a watercolor style' \
  --seed 42 --output /outputs/edited.mp4
```

The [A100 pipeline](../../../models/ditto/README.md) runs in BF16 at
832 × 480 with 50 steps, guidance 5 and sigma shift 5. It saves the edited
clip at 20 fps.

## Evaluation

The [IVEBench Short diagnostic](../../../../evaluation/ivebench_ditto/README.md)
downloads three clips and measures frame-to-frame stability. A stable video
can still miss the requested edit.

```sh
bash tianyi/platforms/MUXI_C500/ditto/run.sh --evaluate
```

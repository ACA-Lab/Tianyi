# VidToMe

M000921 edits a 16-frame source clip with Stable Diffusion 1.5. It inverts the source using DDIM for 30 steps and performs 30 editing steps with CFG 7.5. The author preprocessor resizes to fill and center-crops to 512 × 512. The command writes individual PNGs and an H.264 video under the output directory. [VidToMe implementation](https://huggingface.co/jadechoghari/VidToMe/tree/b87f024a28fdd0ce40251f7ad4b71351d6ab8eeb) · [Author repository](https://github.com/lixirui142/VidToMe)

Example input · [road-motion.mp4](road-motion.mp4)

```sh
bash tianyi/models/vidtome/run.sh --video /workspace/tianyi/models/vidtome/road-motion.mp4 --source-prompt "A winding road through hills" --edit-prompt "A winding road through hills, rendered as a detailed watercolor illustration" --output-dir /outputs/watercolor
python3 evaluation/davis_vidtome/evaluate.py --model vidtome
```

Mean CLIP cosine similarity between the edited frames and their target captions was **0.283751** across 15 DAVIS clips on one A100. [Evaluation](../../../evaluation/davis_vidtome)

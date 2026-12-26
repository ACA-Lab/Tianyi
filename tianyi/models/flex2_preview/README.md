# Flex.2 Preview

This entry runs the author's text-to-image workflow. It generates 1024 × 1024 images with a fixed 50-step Euler sampler and ComfyUI's Simple scheduler. [Checkpoint](https://huggingface.co/ostris/Flex.2-preview/tree/04512ad16ef6072afba83ec30fa2f1ea95cd5636)

```sh
bash tianyi/models/flex2_preview/run.sh --prompt "A greenhouse at sunrise" --seed 42 --output /outputs/flex2_preview/sample.png
python3 evaluation/geneval/evaluate.py --model flex2_preview
```

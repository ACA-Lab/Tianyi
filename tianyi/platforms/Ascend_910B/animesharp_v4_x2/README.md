# AnimeSharp V4 2× on Ascend 910B

Upscale the sample with the [Hugging Face checkpoint](https://huggingface.co/Kim2091/2x-AnimeSharpV4) or score all 14 [Set14](../../../../evaluation/set14_sr/) images.

```bash
bash tianyi/platforms/Ascend_910B/animesharp_v4_x2/run.sh --image /workspace/tianyi/models/animesharp_v4_x2/bench-128.png --output /outputs/restored.png
python3 -m evaluation.set14_sr.evaluate_ascend910b --model animesharp_v4_x2
```

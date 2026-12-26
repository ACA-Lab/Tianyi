# AnimeSharp 4× on Ascend 910B

Upscale the sample with the [Hugging Face checkpoint](https://huggingface.co/Kim2091/AnimeSharp) or score all 14 [Set14](../../../../evaluation/set14_sr/) images.

```bash
bash tianyi/platforms/Ascend_910B/animesharp_x4/run.sh --image /workspace/tianyi/models/animesharp_x4/bench-128.png --output /outputs/restored.png
python3 -m evaluation.set14_sr.evaluate_ascend910b --model animesharp_x4
```

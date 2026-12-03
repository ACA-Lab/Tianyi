# Super Cereal SDXL

The A100 run applied Super Cereal SDXL to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/ostris/super-cereal-sdxl-lora/tree/89e228d4c5aec115d3db467640570558a94f0b48)

```sh
bash tianyi/models/super_cereal_sdxl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/super_cereal_sdxl/bench.png
python3 evaluation/geneval/evaluate.py --model super_cereal_sdxl
```

GenEval accepted 75/80 single-object images and 13/20 two-object images. The category mean was **0.79375**. [Evaluation](../../../evaluation/geneval)

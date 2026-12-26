# X-mix V2.0 on MetaX C500

[X-mix V2.0](https://huggingface.co/les-chien/X-mix/tree/6c366cbfe8cb2ad5773d69fb176351d30a75d1a1)
is an SD 1.5 illustration checkpoint. The first pass generates a 512 × 512
latent image. The second doubles its resolution with bicubic interpolation
and refines it at strength 0.55. Both passes use 20 DPM++ SDE Karras steps,
guidance 5 and eta 0.67.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads X-mix
and the [OrangeMix VAE](https://huggingface.co/WarriorMama777/OrangeMixs)
from Hugging Face. The VAE decodes the 1024 × 1024 output in FP32.

```sh
bash tianyi/platforms/MUXI_C500/x_mix_v2/run.sh \
  --prompt 'a blue sailboat on a lake' --seed 42 --output /outputs/boat.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts with CPU seeds 42–141. Both the positive prompt and the empty
negative prompt use the penultimate CLIP layer.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model x_mix_v2
```

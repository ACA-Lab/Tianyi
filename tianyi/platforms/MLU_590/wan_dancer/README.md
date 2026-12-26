# Wan-Dancer 14B on MLU590

[Wan-Dancer](https://github.com/Wan-Video/Wan-Dancer) animates a still image to music. The global stage plans the motion in 48 steps. The local stage uses the first and last frames of that preview to refine the dance in 24 steps.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the [weights](https://huggingface.co/Wan-AI/Wan-Dancer-14B/tree/85ce88dd8d025459dcf0fe93982d6da8b9002957) from Hugging Face.

The launcher reads the audio from `$HF_HOME/tianyi/wan-dancer/KPopDance_5s.wav`. Place your authorized five-second clip there. If `HF_HOME` is unset, use `~/.cache/huggingface`. Run from the repository root with two MLU590 cards.

Example input · [full-person.jpg](../../../models/wan_dancer/full-person.jpg)

```bash
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/wan_dancer/run.sh \
  --image /workspace/tianyi/models/wan_dancer/full-person.jpg \
  --prompt 'A person turns and raises both arms' \
  --seed 42 --output /outputs/dance.mp4
```

Both stages use the same audio and seed. The final video has 144 frames at 720 × 1280 and 30 fps.

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan_dancer
```

VBench-I2V uses 15 image and prompt pairs with seeds 42–56 and reports the mean of ten dimensions. The reference run used CFG 5 and shift 5. Generation uses cards 0 and 1 by default. The scorer uses card 0. Set `MLU_CARDS` and `MLU_CARD` to select different devices.

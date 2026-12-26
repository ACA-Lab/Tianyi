# Taiyi Stable Diffusion 1B Chinese v0.1 on MetaX C500

Taiyi Stable Diffusion 1B Chinese v0.1 is a text-to-image model for Chinese prompts.
The C500 launcher uses the same tokenizer, weights and inference code
as A100. Both use FP16, 512 × 512 images, 50 PNDM steps, guidance 7.5
and a CPU noise generator.
[Published checkpoint](https://huggingface.co/IDEA-CCNL/Taiyi-Stable-Diffusion-1B-Chinese-v0.1/tree/8de752b2bb2f8a951d16654254a3a46568c8584b)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/taiyi_sd_1b_chinese/run.sh \
  --prompt '春日庭院中的木椅和花盆' --seed 42 \
  --output /outputs/taiyi_sd_1b_chinese/courtyard.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.26875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model taiyi_sd_1b_chinese
```

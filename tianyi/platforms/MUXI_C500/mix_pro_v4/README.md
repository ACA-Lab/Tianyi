# MIX-Pro V4 on MetaX C500

[MIX-Pro V4](https://huggingface.co/AIARTCHAN/MIX-Pro-V4) generates
illustrations from text. DPM++ 2M Karras runs for 20 steps at 512 × 768
with guidance 7. UltraSharp enlarges the image before eight refinement
steps at strength 0.5. The final image measures 1024 × 1536.

## Inference

Follow the [C500 setup](../README.md#setup) to build the shared image and
select a render node. The first run downloads the
[checkpoint](https://huggingface.co/GIMG/AIChan_Model/blob/main/Blend/MIX-Pro/V4/MIX-Pro-V4.safetensors),
[SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
and [UltraSharp](https://huggingface.co/Kim2091/UltraSharp) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/mix_pro_v4/run.sh \
  --prompt 'a lighthouse on a rocky coast at sunset' --seed 42 --output /outputs/mix_pro_v4.png
```

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) from the repository root.
The CPU evaluator scores the refined images for the first 100 prompts
with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mix_pro_v4
```

# Calcuis LTXV 0.9.6 Dev F16 on MetaX C500

[Calcuis LTXV 0.9.6 Dev](https://huggingface.co/calcuis/ltxv0.9.6-gguf) generates a 65-frame, 512 × 512 video from a text prompt. The [A100 workflow](../../../models/calcuis_ltxv_096_dev_f16/workflow.json) uses 30 res_multistep steps and CFG 3. It conditions the model at 25 fps and writes H.264 video at 24 fps.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the Dev F16 GGUF, Pig VAE and [T5-XXL FP16](https://huggingface.co/comfyanonymous/flux_text_encoders) on first use. The denoiser and VAE run in BF16 and the text encoder runs in FP16.

```bash
bash tianyi/platforms/MUXI_C500/calcuis_ltxv_096_dev_f16/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses the same 15 prompts and seeds 42–56 as A100. The 16-dimension mean was 0.555326 on C500 and 0.556349 on A100.

```bash
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model calcuis_ltxv_096_dev_f16
```

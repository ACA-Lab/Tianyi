# Counterfeit v3.0 on MetaX C500

Counterfeit v3.0 generates anime illustrations from text. Both platforms use
the bundled FP16 VAE, 50 PNDM steps, guidance 7.5, and CPU-seeded noise at
512 × 512. The runner downloads the checkpoint and pipeline configuration.
[Hugging Face weights](https://huggingface.co/gsdf/Counterfeit-V3.0/tree/d8ce63b3eb8e9102e54b3fcc07f9cb7a28ef30fc) ·
[ModelScope pipeline configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md).

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
bash tianyi/platforms/MUXI_C500/counterfeit_v3_0/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model counterfeit_v3_0
```

With the same [GenEval scorer](../../../../evaluation/geneval/README.md), the
100 archived C500 images scored **0.73125** and the A100 images scored **0.725**.

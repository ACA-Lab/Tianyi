# Replicant v2.0 on MetaX C500

Replicant v2.0 generates illustrations and photos from text. Both platforms use the author's 640 × 960 recipe with 25 DPM++ 2M Karras steps, guidance 10 and a seeded CPU generator. They encode the prompt in FP16 on CPU, denoise in FP16 and decode with the FP32 VAE. [Checkpoint and author recipe](https://huggingface.co/gsdf/Replicant-V2.0/tree/b307098c41be34b3bc027b3c867b85da8b76c10a)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the model and pipeline configuration. [C500 setup](../README.md#setup)

```sh
bash tianyi/platforms/MUXI_C500/replicant_v2_0/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

C500 uses eager CLIP attention on the CPU and projects the 640-channel UNet activations in blocks of 4,800 rows.

## Evaluation

Use the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md) with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model replicant_v2_0
```

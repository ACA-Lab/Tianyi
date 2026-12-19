# LightX2V Wan2.1 14B CausVid on MLU590

[Wan2.1 CausVid](https://huggingface.co/lightx2v/Wan2.1-T2V-14B-CausVid) generates three overlapping fragments from a text prompt. Together they form a 225-frame video at 832 × 480 and 16 fps. Both platforms use the [nine-step schedule](../../../models/lightx2v_wan21_causvid/sampling.json), guidance 6 and shift 8.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once per cache. The first run downloads the checkpoint, text encoder, tokenizer and VAE from Hugging Face. The transformer stays on the MLU during denoising. The CPU computes the rotary embeddings in double precision.

```sh
bash tianyi/platforms/MLU_590/lightx2v_wan21_causvid/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/causvid.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with seeds 42–56 and scores them on CPU. The mean across 16 dimensions was **0.657942** on MLU590 and **0.672630** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model lightx2v_wan21_causvid
```

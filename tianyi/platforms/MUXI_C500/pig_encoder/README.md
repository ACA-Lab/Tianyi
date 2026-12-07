# Pig Encoder on MetaX C500

Pig Encoder is a T5 text conditioner for diffusion pipelines. It uses the author's SD3 loader and Q4_0 GGUF checkpoint. The inference command saves the mean of all 77 conditioning token vectors as a NumPy array. [Hugging Face checkpoint](https://huggingface.co/calcuis/pig-encoder/tree/9a815b07068e86aba6f4fbf5f8913b544f64907a)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/pig_encoder/run.sh --text 'A horse standing in a field' --output /outputs/embedding.npy
```

The evaluation compares cosine similarity with the human ratings for all 1,500 GLUE STS-B validation pairs. Spearman correlation was 0.2579255 on A100 and 0.2579248 on C500. [Dataset and evaluation](../../../../evaluation/glue_stsb/README.md)

```sh
python3 -m evaluation.glue_stsb.evaluate_MUXIC500 --model pig_encoder
```

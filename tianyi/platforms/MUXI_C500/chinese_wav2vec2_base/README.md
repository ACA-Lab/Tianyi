# Chinese Wav2Vec2 Base on MetaX C500

Chinese Wav2Vec2 Base converts audio into acoustic features. Both platforms use the same published weights and save the projected FP32 features as a Torch tensor. [Hugging Face checkpoint](https://huggingface.co/TencentGameMate/chinese-wav2vec2-base/tree/3991242c806928916fff4a8c0e4f76acf661b743)

Build the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render node, and put the input WAV under the directory mounted at `/outputs`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/chinese_wav2vec2_base/run.sh --audio /outputs/example.wav --output /outputs/features.pt
```

The AISHELL-1 evaluation measures pretraining loss per masked acoustic frame. The archived means across 1,973 masked frames were 2.442086 on C500 and 2.433578 on A100. [Dataset and scoring](../../../../evaluation/aishell1_pretraining/README.md)

```sh
python3 -m evaluation.aishell1_pretraining.evaluate_MUXIC500 --model chinese_wav2vec2_base
```

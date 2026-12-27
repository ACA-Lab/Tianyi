# QuantStack FLUX.2 Klein 9B KV GGUF on Ascend 910B

The launcher downloads [the checkpoint](https://huggingface.co/QuantStack/FLUX.2-Klein-9B-KV-GGUF), text encoder and VAE from Hugging Face. The Q6_K model keeps its key and value cache on the CPU and resets it for each image.

```bash
bash tianyi/platforms/Ascend_910B/quantstack_klein_9b_kv_gguf/run.sh \
  --image /outputs/input.jpg --prompt 'Turn the scene into a watercolor.' \
  --seed 42 --output /outputs/edit.png
```

Score the 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) edits with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model quantstack_klein_9b_kv_gguf
```

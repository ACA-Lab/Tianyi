# FLUX.2 Klein Base 4B image editing

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/flux2_klein_base_4b_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_4b_edit/castle.jpg \
  --prompt 'Transfer the image into a hand-sculpted claymation style.' \
  --seed 42 --output /outputs/edited.png
```

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_klein_base_4b_edit
```

The A100 runner loads the released BF16 pipeline with model CPU offload. It passes each original RGB fixture as a single reference in the native image list and requests a 1024 × 1024 output. The FlowMatch Euler scheduler uses 50 steps, guidance 4.0 and the fixture’s CUDA seed. Diffusers 0.39.0 provides the scored pipeline implementation, with Transformers 4.56.0. The 18 published pipeline files match the [scored ModelScope revision](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-4B/files?Revision=b015ee8aaeadbaf3242afc5b36249b38f2c6f7cd) byte-for-byte. [Model revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d)

Archived run `M000239-edit-05` generated and scored all 50 images. Its ImgEdit Judge mean was **3.56/5 (0.712)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)

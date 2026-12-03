"""Install a pretrained textual-inversion token in a Diffusers pipeline."""

from functools import partial

from huggingface_hub import hf_hub_download


def load_embedding(pipe, source, token):
    embedding = hf_hub_download(**source)
    resize = pipe.text_encoder.resize_token_embeddings
    # The learned vectors replace the new rows immediately.
    pipe.text_encoder.resize_token_embeddings = partial(resize, mean_resizing=False)
    try:
        pipe.load_textual_inversion(embedding, token=token)
    finally:
        pipe.text_encoder.resize_token_embeddings = resize

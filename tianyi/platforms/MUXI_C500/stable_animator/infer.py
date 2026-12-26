"""Animate a reference image with pose maps on MetaX C500."""

from unittest.mock import patch

from diffusers.models.attention_processor import AttnProcessor2_0

from tianyi.models.stable_animator import infer

if __name__ == "__main__":
    with patch.object(infer, "XFormersAttnProcessor", AttnProcessor2_0):
        infer.main()

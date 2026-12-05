"""ChatGLM tokenizer compatibility with Transformers padding calls."""

from kolors.models.tokenization_chatglm import ChatGLMTokenizer


class KolorsTokenizer(ChatGLMTokenizer):
    def _pad(self, *args, padding_side=None, **kwargs):
        if padding_side is not None:
            self.padding_side = padding_side
        return super()._pad(*args, **kwargs)

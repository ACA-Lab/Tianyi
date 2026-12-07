"""Score a text continuation with ShapeLLM 7B Omni on MetaX C500."""

from tianyi.models.continuation_likelihood import main
from tianyi.models.shapellm_7b_omni.infer import load

if __name__ == "__main__":
    main(load)

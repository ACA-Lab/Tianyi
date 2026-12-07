"""Complete a raw question with the Nagayama Mistral checkpoint on MLU590."""

import sys

if __name__ == "__main__":
    sys.modules["deepspeed"] = None

    from tianyi.models.nagayama_mistral.infer import main

    main("mlu:0")

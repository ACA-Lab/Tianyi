"""Run VAREdit 2B image editing on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision


def load_stock_t5():
    # Transformers 4.51 selects Apex RMSNorm when the import succeeds.
    packages = ("apex.normalization", "deepspeed")
    original = {name: sys.modules[name] for name in packages if name in sys.modules}
    sys.modules.update(dict.fromkeys(packages))
    try:
        from transformers.models.t5 import modeling_t5
    finally:
        for name in packages:
            sys.modules.pop(name, None)
        sys.modules.update(original)

    if modeling_t5.T5LayerNorm.__module__ != modeling_t5.__name__:
        raise RuntimeError("VAREdit requires the stock Transformers T5LayerNorm")


if __name__ == "__main__":
    load_stock_t5()

    from tianyi.models.varedit.infer import main

    set_precision()
    main()

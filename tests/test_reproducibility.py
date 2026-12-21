from leaklens.fixes import advice
from leaklens.scanner import scan_source

SPLIT = "from sklearn.model_selection import train_test_split\n"


def kinds(src):
    return {f.kind for f in scan_source(src)}


def test_tts_without_random_state_is_low():
    fs = scan_source(SPLIT + "a = train_test_split(X, y)\n")
    f = next(x for x in fs if x.kind == "no_random_state")
    assert f.severity == "low"


def test_tts_with_random_state_is_clean():
    # no reproducibility finding; the separate no_stratify advisory for this
    # source is covered in tests/test_no_stratify.py
    assert "no_random_state" not in kinds(
        SPLIT + "a = train_test_split(X, y, random_state=42)\n"
    )


def test_tts_star_kwargs_not_flagged():
    # a ** expansion can carry random_state; the scanner must not assume absence
    assert "no_random_state" not in kinds(
        SPLIT + "opts = {'random_state': 0}\na = train_test_split(X, y, **opts)\n"
    )


def test_kfold_shuffle_without_seed():
    fs = scan_source(
        "from sklearn.model_selection import KFold\nkf = KFold(5, shuffle=True)\n"
    )
    assert "no_random_state" in {f.kind for f in fs}


def test_kfold_shuffle_with_seed_clean():
    src = "from sklearn.model_selection import KFold\nkf = KFold(5, shuffle=True, random_state=42)\n"
    assert not scan_source(src)


def test_kfold_without_shuffle_is_clean():
    src = "from sklearn.model_selection import KFold\nkf = KFold(5)\n"
    assert not scan_source(src)


def test_stratified_kfold_shuffle_without_seed():
    src = "from sklearn.model_selection import StratifiedKFold\nskf = StratifiedKFold(n_splits=5, shuffle=True)\n"
    assert "no_random_state" in kinds(src)


def test_repeated_kfold_always_shuffles():
    src = "from sklearn.model_selection import RepeatedKFold\nrkf = RepeatedKFold(n_splits=5, n_repeats=2)\n"
    assert "no_random_state" in kinds(src)
    src2 = (
        "from sklearn.model_selection import RepeatedKFold\n"
        "rkf = RepeatedKFold(n_splits=5, n_repeats=2, random_state=7)\n"
    )
    assert "no_random_state" not in kinds(src2)


def test_module_attribute_call_form():
    src = "import sklearn.model_selection as ms\nkf = ms.KFold(5, shuffle=True)\n"
    assert "no_random_state" in kinds(src)


def test_combined_with_leak_reports_both():
    src = (
        "from sklearn.preprocessing import StandardScaler\n"
        + SPLIT
        + "X = StandardScaler().fit_transform(X)\na = train_test_split(X, y)\n"
    )
    assert {"preprocess_before_split", "no_random_state"} <= kinds(src)


def test_fix_hint_registered():
    assert "random_state" in advice("no_random_state")


TORCH = "import torch\nfrom torch.utils.data import random_split\n"


def test_random_split_without_generator_is_low():
    fs = scan_source(TORCH + "tr, va = random_split(ds, [0.8, 0.2])\n")
    f = next(x for x in fs if x.kind == "no_random_state")
    assert f.severity == "low"
    assert "random_split" in f.detail


def test_random_split_qualified_call_flagged():
    src = "import torch\ntr, va = torch.utils.data.random_split(ds, [80, 20])\n"
    assert "no_random_state" in kinds(src)


def test_random_split_module_and_import_aliases_flagged():
    module_alias = (
        "import torch.utils.data as tud\ntr, va = tud.random_split(ds, [80, 20])\n"
    )
    import_alias = (
        "from torch.utils.data import random_split as rs\ntr, va = rs(ds, [80, 20])\n"
    )
    assert "no_random_state" in kinds(module_alias)
    assert "no_random_state" in kinds(import_alias)


def test_random_split_generator_none_flagged():
    src = TORCH + "tr, va = random_split(ds, [80, 20], generator=None)\n"
    assert "no_random_state" in kinds(src)
    positional = TORCH + "tr, va = random_split(ds, [80, 20], None)\n"
    assert "no_random_state" in kinds(positional)


def test_random_split_with_generator_keyword_is_clean():
    src = (
        TORCH
        + "g = torch.Generator().manual_seed(42)\n"
        + "tr, va = random_split(ds, [80, 20], generator=g)\n"
    )
    assert "no_random_state" not in kinds(src)


def test_random_split_with_positional_generator_is_clean():
    # generator is the third positional parameter
    src = (
        TORCH
        + "tr, va = random_split(ds, [80, 20], torch.Generator().manual_seed(1))\n"
    )
    assert "no_random_state" not in kinds(src)


def test_random_split_after_global_torch_seed_is_clean():
    # random_split uses the global generator when none is passed, and manual_seed seeds it
    src = TORCH + "torch.manual_seed(0)\ntr, va = random_split(ds, [80, 20])\n"
    assert "no_random_state" not in kinds(src)


def test_random_split_after_aliased_torch_manual_seed_is_clean():
    module_alias = (
        "import torch as t\n"
        "from torch.utils.data import random_split\n"
        "t.manual_seed(0)\ntr, va = random_split(ds, [80, 20])\n"
    )
    import_alias = (
        "import torch\n"
        "from torch import manual_seed as seed\n"
        "from torch.utils.data import random_split\n"
        "seed(0)\ntr, va = random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" not in kinds(module_alias)
    assert "no_random_state" not in kinds(import_alias)


def test_random_split_after_imported_seed_helper_is_flagged():
    # Imported helpers are not inspected: do not assume they seed torch.
    for src in (
        TORCH
        + "from lightning import seed_everything\n"
        + "seed_everything(7)\ntr, va = random_split(ds, [80, 20])\n",
        TORCH
        + "from transformers import set_seed\n"
        + "set_seed(7)\ntr, va = random_split(ds, [80, 20])\n",
        TORCH + "seed_everything(7)\ntr, va = random_split(ds, [80, 20])\n",
        TORCH + "set_seed(7)\ntr, va = random_split(ds, [80, 20])\n",
    ):
        assert "no_random_state" in kinds(src)


def test_random_split_generator_method_seed_is_not_global_seed():
    # seeding an unrelated generator does not make the global-RNG split reproducible
    src = (
        TORCH
        + "g = torch.Generator()\ng.manual_seed(0)\n"
        + "tr, va = random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" in kinds(src)
    inline = (
        TORCH
        + "torch.Generator().manual_seed(0)\n"
        + "tr, va = random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" in kinds(inline)


def test_random_split_unknown_star_expansion_flagged():
    # An unknown *args/**kwargs might carry a generator, but do not assume it
    # does: flag rather than silently suppressing a possible unseeded split.
    assert "no_random_state" in kinds(TORCH + "a = random_split(*parts)\n")
    assert "no_random_state" in kinds(
        TORCH + "opts = {'generator': g}\na = random_split(ds, [80, 20], **opts)\n"
    )
    assert "no_random_state" not in kinds(
        TORCH
        + "g = torch.Generator().manual_seed(0)\n"
        + "opts = {'drop_last': False}\n"
        + "a = random_split(ds, [80, 20], generator=g, **opts)\n"
    )


def test_random_split_without_torch_import_ignored():
    # an unrelated library's random_split must not be flagged
    assert "no_random_state" not in kinds("a = random_split(ds, [0.8, 0.2])\n")
    # a qualified call on another module is unrelated even in a torch file
    assert "no_random_state" not in kinds(
        "import torch\na = other.random_split(ds, [0.8, 0.2])\n"
    )


def test_random_split_finding_advice_mentions_generator():
    assert "generator" in advice("no_random_state")


def test_random_split_bare_with_only_torch_import_is_not_flagged():
    # random_split was not imported from torch: a local/other function is unrelated.
    src = (
        "import torch\n"
        "def random_split(a, b):\n"
        "    return a, b\n"
        "tr, va = random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" not in kinds(src)


def test_random_split_foreign_import_shadowing_ignored():
    src = (
        "import torch\n"
        "from other import random_split\n"
        "tr, va = random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" not in kinds(src)


def test_random_split_torch_submodule_from_imports_flagged():
    first = "from torch.utils import data\ntr, va = data.random_split(ds, [80, 20])\n"
    second = "from torch import utils\ntr, va = utils.data.random_split(ds, [80, 20])\n"
    assert "no_random_state" in kinds(first)
    assert "no_random_state" in kinds(second)


def test_random_split_star_import_from_torch_flagged():
    src = "from torch.utils.data import *\ntr, va = random_split(ds, [80, 20])\n"
    assert "no_random_state" in kinds(src)


def test_random_split_generator_variable_resolution():
    clean = (
        TORCH
        + "g = torch.Generator()\n"
        + "g.manual_seed(0)\n"
        + "tr, va = random_split(ds, [80, 20], generator=g)\n"
    )
    assert "no_random_state" not in kinds(clean)
    from_generator_import = (
        "from torch import Generator\n"
        "from torch.utils.data import random_split\n"
        "g = Generator().manual_seed(0)\n"
        "tr, va = random_split(ds, [80, 20], g)\n"
    )
    assert "no_random_state" not in kinds(from_generator_import)


def test_random_split_possibly_none_or_unknown_generator_flagged():
    for value in ("None", "None if flag else torch.Generator()", "make_generator()"):
        src = (
            TORCH
            + f"g = {value}\n"
            + "tr, va = random_split(ds, [80, 20], generator=g)\n"
        )
        assert "no_random_state" in kinds(src), value
    param = (
        TORCH
        + "def split(ds, g):\n"
        + "    return random_split(ds, [80, 20], generator=g)\n"
    )
    assert "no_random_state" in kinds(param)


def test_random_split_seed_after_split_is_flagged():
    src = TORCH + "tr, va = random_split(ds, [80, 20])\ntorch.manual_seed(0)\n"
    assert "no_random_state" in kinds(src)


def test_random_split_seed_in_unrelated_function_is_flagged():
    src = (
        TORCH
        + "def setup():\n    torch.manual_seed(0)\n"
        + "def make_split(ds):\n    return random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" in kinds(src)


def test_random_split_seed_in_other_branch_is_flagged():
    src = (
        TORCH
        + "if flag:\n    torch.manual_seed(0)\n"
        + "tr, va = random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" in kinds(src)
    same_branch = (
        TORCH
        + "if flag:\n    torch.manual_seed(0)\n"
        + "    tr, va = random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" not in kinds(same_branch)


def test_random_split_seed_in_same_function_tracks_order():
    before = (
        TORCH
        + "def make_split(ds):\n"
        + "    torch.manual_seed(0)\n"
        + "    return random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" not in kinds(before)
    after = (
        TORCH
        + "def make_split(ds):\n"
        + "    tr, va = random_split(ds, [80, 20])\n"
        + "    torch.manual_seed(0)\n"
        + "    return tr, va\n"
    )
    assert "no_random_state" in kinds(after)


def test_random_split_module_seed_before_function_definition_is_clean():
    src = (
        TORCH
        + "torch.manual_seed(0)\n"
        + "def make_split(ds):\n"
        + "    return random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" not in kinds(src)


def test_random_split_multiple_calls_track_each_generator_and_seed():
    mixed = (
        TORCH
        + "g = torch.Generator().manual_seed(0)\n"
        + "a = random_split(ds, [80, 20], generator=g)\n"
        + "b = random_split(ds, [80, 20])\n"
    )
    assert len([f for f in scan_source(mixed) if f.kind == "no_random_state"]) == 1
    ordered = (
        TORCH
        + "a = random_split(ds, [80, 20])\n"
        + "torch.manual_seed(0)\n"
        + "b = random_split(ds, [80, 20])\n"
    )
    assert len([f for f in scan_source(ordered) if f.kind == "no_random_state"]) == 1


def test_random_split_unrelated_seed_calls_do_not_suppress():
    for prefix in (
        "torch.cuda.manual_seed(0)\n",
        "manual_seed(0)\n",
        "self.set_seed(0)\n",
        "numpy.random.seed(0)\n",
    ):
        src = TORCH + prefix + "tr, va = random_split(ds, [80, 20])\n"
        assert "no_random_state" in kinds(src), prefix


def test_random_split_after_module_aliased_seed_helper_is_flagged():
    src = (
        TORCH
        + "import lightning.pytorch as pl\n"
        + "pl.seed_everything(7)\n"
        + "tr, va = random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" in kinds(src)
    random_module_seed = (
        TORCH
        + "torch.random.manual_seed(7)\n"
        + "tr, va = random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" not in kinds(random_module_seed)


def test_random_split_incomplete_or_keyword_call_shapes():
    assert "no_random_state" in kinds(TORCH + "random_split()\n")
    assert "no_random_state" in kinds(TORCH + "random_split(ds)\n")
    assert "no_random_state" not in kinds(
        TORCH + "random_split(ds, lengths=[80, 20], generator=torch.Generator())\n"
    )


def test_random_split_finding_is_deterministic():
    src = (
        TORCH
        + "def setup():\n    torch.manual_seed(0)\n"
        + "random_split(ds, [80, 20])\n"
    )
    first = [
        (f.kind, f.severity, f.column, f.detail, f.stable_key) for f in scan_source(src)
    ]
    second = [
        (f.kind, f.severity, f.column, f.detail, f.stable_key) for f in scan_source(src)
    ]
    assert first == second


def test_random_split_torch_submodule_aliases_are_not_global_seeders():
    for prefix in (
        "from torch import cuda\ncuda.manual_seed(0)\n",
        "import torch.cuda as cuda\ncuda.manual_seed(0)\n",
        "from torch.cuda import manual_seed as cuda_seed\ncuda_seed(0)\n",
    ):
        src = TORCH + prefix + "tr, va = random_split(ds, [80, 20])\n"
        assert "no_random_state" in kinds(src), prefix
    for prefix in (
        "from torch import random as r\nr.manual_seed(0)\n",
        "import torch.random as tr\ntr.manual_seed(0)\n",
    ):
        src = TORCH + prefix + "tr, va = random_split(ds, [80, 20])\n"
        assert "no_random_state" not in kinds(src), prefix


def test_random_split_generator_name_shadowed_by_bindings():
    for body in (
        "def f(ds, g):\n    return random_split(ds, [80, 20], generator=g)\n",
        "for g in gens:\n    random_split(ds, [80, 20], generator=g)\n",
        "for g in gens:\n    pass\nrandom_split(ds, [80, 20], generator=g)\n",
        "try:\n    pass\nexcept Exception as g:\n"
        "    random_split(ds, [80, 20], generator=g)\n",
        "with open(p) as g:\n    random_split(ds, [80, 20], generator=g)\n",
    ):
        src = TORCH + "g = torch.Generator().manual_seed(0)\n" + body
        assert "no_random_state" in kinds(src), body


def test_random_split_generator_rebinding_analysis():
    conditional = (
        TORCH
        + "g = torch.Generator().manual_seed(0)\n"
        + "if flag:\n    g = None\n"
        + "random_split(ds, [80, 20], generator=g)\n"
    )
    assert "no_random_state" in kinds(conditional)
    overridden = (
        TORCH
        + "g = None\n"
        + "g = torch.Generator().manual_seed(0)\n"
        + "random_split(ds, [80, 20], generator=g)\n"
    )
    assert "no_random_state" not in kinds(overridden)
    self_seeded = (
        TORCH
        + "g = torch.Generator()\n"
        + "g = g.manual_seed(0)\n"
        + "random_split(ds, [80, 20], generator=g)\n"
    )
    assert "no_random_state" not in kinds(self_seeded)


def test_random_split_conditional_seed_expressions_do_not_suppress():
    for seed in (
        "torch.manual_seed(0) if flag else None\n",
        "flag and torch.manual_seed(0)\n",
        "flag or torch.manual_seed(0)\n",
    ):
        src = TORCH + seed + "random_split(ds, [80, 20])\n"
        assert "no_random_state" in kinds(src), seed
    module_seed = (
        TORCH + "torch.manual_seed(0)\nif flag:\n    random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" not in kinds(module_seed)


def test_random_split_walrus_generator_is_clean():
    src = (
        TORCH
        + "random_split(ds, [80, 20], generator=(g := torch.Generator().manual_seed(0)))\n"
    )
    assert "no_random_state" not in kinds(src)


def test_random_split_local_seed_helper_is_clean():
    for name in ("set_seed", "seed_everything"):
        for seed in ("torch.manual_seed(0)", "torch.random.manual_seed(0)"):
            src = (
                TORCH
                + f"def {name}():\n    {seed}\n"
                + f"{name}()\nrandom_split(ds, [80, 20])\n"
            )
            assert "no_random_state" not in kinds(src), (name, seed)
    alias = (
        TORCH
        + "from torch import manual_seed\n"
        + "def set_seed():\n    manual_seed(0)\n"
        + "set_seed()\nrandom_split(ds, [80, 20])\n"
    )
    assert "no_random_state" not in kinds(alias)


def test_random_split_non_torch_seed_helper_is_flagged():
    for body in (
        "    import random\n    random.seed(0)\n",
        "    import numpy as np\n    np.random.seed(0)\n",
        "    pass\n",
        "    print('seeded')\n",
        "    torch.Generator().manual_seed(0)\n",
        "    g = torch.Generator()\n    g.manual_seed(0)\n",
        "    torch.cuda.manual_seed(0)\n",
    ):
        src = (
            TORCH
            + f"def seed_everything():\n{body}"
            + "seed_everything()\nrandom_split(ds, [80, 20])\n"
        )
        assert "no_random_state" in kinds(src), body


def test_random_split_conditional_or_late_seed_helper_is_flagged():
    for body in (
        "def set_seed():\n    if flag:\n        torch.manual_seed(0)\n",
        "def set_seed():\n    if flag:\n        return\n    torch.manual_seed(0)\n",
    ):
        src = TORCH + body + "set_seed()\nrandom_split(ds, [80, 20])\n"
        assert "no_random_state" in kinds(src), body
    conditional_call = (
        TORCH
        + "def set_seed():\n    torch.manual_seed(0)\n"
        + "if flag:\n    set_seed()\n"
        + "random_split(ds, [80, 20])\n"
    )
    assert "no_random_state" in kinds(conditional_call)
    after_split = (
        TORCH
        + "def set_seed():\n    torch.manual_seed(0)\n"
        + "random_split(ds, [80, 20])\nset_seed()\n"
    )
    assert "no_random_state" in kinds(after_split)
    before_definition = (
        TORCH
        + "set_seed()\nrandom_split(ds, [80, 20])\n"
        + "def set_seed():\n    torch.manual_seed(0)\n"
    )
    assert "no_random_state" in kinds(before_definition)


def test_random_split_shadowed_seed_helper_is_flagged():
    for src in (
        TORCH
        + "def set_seed():\n    torch.manual_seed(0)\n"
        + "set_seed = lambda: None\n"
        + "set_seed()\nrandom_split(ds, [80, 20])\n",
        TORCH
        + "def set_seed():\n    torch.manual_seed(0)\n"
        + "def make_split(set_seed):\n"
        + "    set_seed()\n"
        + "    return random_split(ds, [80, 20])\n",
    ):
        assert "no_random_state" in kinds(src)


def test_random_split_local_definition_shadows_torch_star_import():
    for body in (
        "def random_split(a, b):\n    return a, b\n",
        "random_split = lambda a, b: (a, b)\n",
    ):
        src = "from torch.utils.data import *\n" + body + "random_split(ds, [80, 20])\n"
        assert "no_random_state" not in kinds(src), body

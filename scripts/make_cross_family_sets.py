"""Generate the aligned training and test sets for one cross-family config.

No model is trained. Training points come from
``examples/train_crossfamily_<family>_demod.yaml``; the test sets use mass
ratios midway between training nodes, for the training family and for the
TEOBResumS and NRHybSur3dq8 injections, all in the reference's convention.

    python scripts/make_cross_family_sets.py phenom
    python scripts/make_cross_family_sets.py seob
"""
import argparse
from pathlib import Path

from heron.train import generate_training_data_fixed
from heron.utils import load_yaml

TEST_Q = [0.505, 0.625, 0.745, 0.865, 0.955]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("family", choices=["phenom", "seob"])
    parser.add_argument("--out", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    settings = load_yaml(
        root / "examples" / f"train_crossfamily_{args.family}_demod.yaml")["training"]
    args.out.mkdir(parents=True, exist_ok=True)

    path = args.out / f"crossfamily_{args.family}_train.h5"
    generate_training_data_fixed(settings).save(str(path))
    print(f"wrote {path}")

    for name in [settings["approximant"], "TEOBResumS", "NRHybSur3dq8"]:
        path = args.out / f"crossfamily_test_{name}.h5"
        if path.exists():
            continue
        test = {**settings, "approximant": name, "mass_ratios": TEST_Q}
        generate_training_data_fixed(test).save(str(path))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

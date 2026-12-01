"""Command line trainer/inference for MOSAIC NumPy baseline."""

import argparse
import numpy as np

from mosaic_predictor import MOSAICPredictor, train_from_npz


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train", help="fit model from an NPZ training dataset")
    tr.add_argument("data", help="NPZ containing X and task label arrays")
    tr.add_argument("model", help="output model .npz path")
    tr.add_argument("--seed", type=int, default=7)
    pr = sub.add_parser("predict", help="run batch inference")
    pr.add_argument("model", help="model .npz path")
    pr.add_argument("features", help="NPZ containing X")
    pr.add_argument("output", help="output predictions .npz path")
    pr.add_argument("--cvr-horizon-days", type=float, default=7.0)
    args = parser.parse_args()

    if args.command == "train":
        train_from_npz(args.data, args.model, seed=args.seed)
    else:
        model = MOSAICPredictor.load(args.model)
        with np.load(args.features, allow_pickle=False) as d:
            x = d["X"]
        p = model.predict(x)
        np.savez_compressed(
            args.output,
            ctr=p["ctr"],
            cpe_engagement=p["cpe_engagement"],
            cpe_cost_given_engagement=p["cpe_cost_given_engagement"],
            cpe_expected_spend_per_impression=p["cpe_expected_spend_per_impression"],
            cvr_click_to_conversion=p["cvr_click_to_conversion"],
            cvr_probability_by_horizon=p["cvr_probability_by_horizon"](args.cvr_horizon_days),
            cvr_delay_rate=p["cvr_delay_rate"],
            cvr_delay_shape=p["cvr_delay_shape"],
            ltv_mean=p["ltv_mean"],
        )


if __name__ == "__main__":
    main()

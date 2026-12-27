"""Assignment 5 entry point. Run from the BME1322Hw5 environment."""
import argparse
import os

# Avoid a separate BLAS thread pool in each spawned Windows DataLoader worker.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "train", "infer", "report"], default="all")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--resume", action="store_true", help="Reuse completed training runs")
    args = parser.parse_args()
    if args.stage in ("all", "train"):
        from train import device_for
        from ablations import fit_all
        fit_all(device_for(args.device), resume=args.resume)
    if args.stage in ("all", "infer"):
        from infer import infer_all
        infer_all(args.device)
    if args.stage == "all":
        import torch
        from audit_reference import compare
        from check_protocol import audit
        audit()
        compare(torch.device(args.device))
    if args.stage in ("all", "report"):
        from explain import explain
        from reporting import report
        explain(args.device)
        report()


if __name__ == "__main__":
    main()

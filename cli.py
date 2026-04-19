"""
cli.py — forget_me_not Command-Line Interface

Usage:
  python cli.py train
  python cli.py unlearn --strategy retrain
  python cli.py unlearn --strategy gradient-ascent
  python cli.py unlearn --strategy sisa
  python cli.py evaluate --strategy retrain
  python cli.py benchmark
"""

import argparse
import sys
import numpy as np

from data_utils import generate_dataset, make_splits
from train import train_model, evaluate_model, save_model, load_model
from unlearn import naive_retrain, gradient_ascent_unlearn, sisa_unlearn
from evaluate import compare_models, membership_inference_score


def cmd_train(args):
    print("🧠 Training model on full dataset (retain + forget)...\n")
    X, y = generate_dataset(random_state=args.seed)
    X_train, X_forget, X_test, y_train, y_forget, y_test = make_splits(
        X, y, forget_size=args.forget_size, random_state=args.seed
    )

    X_full = np.vstack([X_train, X_forget])
    y_full = np.concatenate([y_train, y_forget])
    forget_indices = np.arange(len(X_train), len(X_full))

    model = train_model(X_full, y_full, random_state=args.seed)
    evaluate_model(model, X_test, y_test, "Original Model (with forget set)")
    save_model(model, forget_indices, X_forget, y_forget)


def cmd_unlearn(args):
    print(f"🔄 Applying unlearning strategy: '{args.strategy}'...\n")
    model, meta = load_model()

    X, y = generate_dataset(random_state=args.seed)
    X_train, X_forget, X_test, y_train, y_forget, y_test = make_splits(
        X, y, forget_size=args.forget_size, random_state=args.seed
    )

    X_full = np.vstack([X_train, X_forget])
    y_full = np.concatenate([y_train, y_forget])
    forget_idx = np.arange(len(X_train), len(X_full))

    if args.strategy == "retrain":
        unlearned = naive_retrain(X_train, y_train, random_state=args.seed)
        label = "Naive Retrain (Exact Unlearning)"
    elif args.strategy == "gradient-ascent":
        unlearned = gradient_ascent_unlearn(
            model, meta["X_forget"], meta["y_forget"], X_train, y_train,
            n_steps=args.steps, lr=args.lr,
        )
        label = f"Gradient Ascent ({args.steps} steps, lr={args.lr})"
    elif args.strategy == "sisa":
        unlearned = sisa_unlearn(X_full, y_full, forget_idx, random_state=args.seed)
        label = "SISA Sharded Retrain"
    else:
        print(f"Unknown strategy '{args.strategy}'. Choose: retrain | gradient-ascent | sisa")
        sys.exit(1)

    evaluate_model(unlearned, X_test, y_test, label)
    compare_models(model, unlearned, meta["X_forget"], X_test, label)


def cmd_evaluate(args):
    print("🔍 Running Membership Inference Attack verification...\n")
    model, meta = load_model()

    X, y = generate_dataset(random_state=args.seed)
    X_train, X_forget, X_test, y_train, y_forget, y_test = make_splits(
        X, y, forget_size=args.forget_size, random_state=args.seed
    )

    result = membership_inference_score(model, meta["X_forget"], X_test)
    print(f"  Forget set confidence : {result['forget_conf_mean']:.4f}")
    print(f"  Test set confidence   : {result['test_conf_mean']:.4f}")
    print(f"  MIA Advantage         : {result['mia_advantage']:.4f}")
    print(f"  Verdict               : {result['verdict']}")


def cmd_benchmark(args):
    """Run all three strategies and compare MIA scores side-by-side."""
    print("📊 Benchmarking all unlearning strategies...\n")

    X, y = generate_dataset(random_state=args.seed)
    X_train, X_forget, X_test, y_train, y_forget, y_test = make_splits(
        X, y, forget_size=args.forget_size, random_state=args.seed
    )
    X_full = np.vstack([X_train, X_forget])
    y_full = np.concatenate([y_train, y_forget])
    forget_idx = np.arange(len(X_train), len(X_full))

    original = train_model(X_full, y_full, random_state=args.seed)
    print(f"\n{'Strategy':<28} {'Test Acc':>10} {'MIA Adv':>10} {'Verdict'}")
    print("-" * 80)

    def _row(label, model):
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(y_test, model.predict(X_test))
        mia = membership_inference_score(model, X_forget, X_test)
        print(f"{label:<28} {acc:>10.4f} {mia['mia_advantage']:>10.4f}  {mia['verdict']}")

    _row("Original", original)
    _row("Naive Retrain", naive_retrain(X_train, y_train, args.seed))
    _row("Gradient Ascent", gradient_ascent_unlearn(original, X_forget, y_forget, X_train, y_train))
    _row("SISA", sisa_unlearn(X_full, y_full, forget_idx, random_state=args.seed))


def main():
    parser = argparse.ArgumentParser(
        prog="forget_me_not",
        description="🧠 forget_me_not — Machine Learning & Machine Unlearning Toolkit",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--forget-size", type=int, default=50, dest="forget_size",
                        help="Number of samples in the forget set (default: 50)")

    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="Train the model on the full dataset")
    p_train.set_defaults(func=cmd_train)

    # unlearn
    p_unlearn = sub.add_parser("unlearn", help="Apply an unlearning strategy")
    p_unlearn.add_argument(
        "--strategy", choices=["retrain", "gradient-ascent", "sisa"],
        default="retrain", help="Unlearning strategy to use"
    )
    p_unlearn.add_argument("--steps", type=int, default=10,
                           help="Steps for gradient-ascent (default: 10)")
    p_unlearn.add_argument("--lr", type=float, default=0.01,
                           help="Learning rate for gradient-ascent (default: 0.01)")
    p_unlearn.set_defaults(func=cmd_unlearn)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Run MIA verification on the saved model")
    p_eval.set_defaults(func=cmd_evaluate)

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Compare all strategies side-by-side")
    p_bench.set_defaults(func=cmd_benchmark)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

"""在獨立 Test split 上回測 PPO、SAC 或 Z-score baseline。"""

import argparse
from pathlib import Path
from zipfile import BadZipFile

import yaml


def main() -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"
    parser = argparse.ArgumentParser(description="執行 Test 回測或比較三種策略")
    parser.add_argument("--algorithm", choices=("ppo", "sac", "baseline", "compare"), required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="PreparedDataset NPZ 路徑")
    parser.add_argument("--model", type=Path, help="單一模型的訓練目錄或 checkpoint ZIP")
    parser.add_argument("--ppo-model", type=Path, help="比較模式的 PPO 訓練目錄或 checkpoint ZIP")
    parser.add_argument("--sac-model", type=Path, help="比較模式的 SAC 訓練目錄或 checkpoint ZIP")
    parser.add_argument("--environment-config", type=Path, default=configs / "environment.yaml")
    parser.add_argument("--baseline-config", type=Path, help="Z-score 規則 YAML，預設 configs/baseline.yaml")
    parser.add_argument("--output", type=Path, required=True, help="新的回測輸出目錄")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    if args.algorithm == "compare":
        if args.model is not None or args.ppo_model is None or args.sac_model is None:
            parser.error("compare requires --ppo-model and --sac-model; omit --model")
    elif args.ppo_model is not None or args.sac_model is not None:
        parser.error("--ppo-model and --sac-model require --algorithm compare")
    if args.algorithm in {"ppo", "sac"} and (args.model is None or args.baseline_config is not None):
        parser.error("ppo and sac require --model; omit --baseline-config")
    if args.algorithm == "baseline" and args.model is not None:
        parser.error("baseline does not accept --model")

    from pairs_trading.evaluation.backtester import evaluate_strategies, evaluate_strategy
    from pairs_trading.evaluation.reporting import write_comparison, write_evaluation

    baseline = args.baseline_config
    if args.algorithm in {"baseline", "compare"} and baseline is None:
        baseline = configs / "baseline.yaml"
    try:
        if args.algorithm == "compare":
            results = evaluate_strategies(
                args.dataset, args.environment_config,
                {"ppo": args.ppo_model, "sac": args.sac_model, "baseline": None},
                baseline_config=baseline,
            )
            path = write_comparison(results, args.output)
        else:
            result = evaluate_strategy(
                args.algorithm, args.dataset, args.environment_config,
                checkpoint=args.model, baseline_config=baseline,
            )
            path = write_evaluation(result, args.output)
    except (OSError, ValueError, yaml.YAMLError, BadZipFile) as error:
        parser.error(str(error))
    print(f"回測完成。輸出位於 {path}")


if __name__ == "__main__":
    main()

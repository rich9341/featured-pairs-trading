"""執行資料準備、模型訓練與獨立 Test 回測。"""

import argparse
from pathlib import Path


def main() -> None:
    configs = Path(__file__).resolve().parents[1] / "configs"
    parser = argparse.ArgumentParser(description="執行配對交易實驗並輸出 Test 回測報告")
    parser.add_argument("--data-config", type=Path, required=True, help="資料設定 YAML")
    parser.add_argument("--algorithm", choices=("ppo", "sac", "both"), default="both", help="訓練演算法，預設 both")
    parser.add_argument("--ppo-config", type=Path, help="PPO 設定 YAML，預設 configs/ppo.yaml")
    parser.add_argument("--sac-config", type=Path, help="SAC 設定 YAML，預設 configs/sac.yaml")
    parser.add_argument("--agent-config", type=Path, help="單演算法模式的設定檔別名")
    parser.add_argument("--environment-config", type=Path, default=configs / "environment.yaml")
    parser.add_argument("--baseline-config", type=Path, default=configs / "baseline.yaml")
    parser.add_argument("--output", type=Path, required=True, help="新的實驗輸出目錄")
    parser.add_argument("--seed", type=int, help="覆寫所選演算法 YAML 的 seed")
    parser.add_argument("--timesteps", type=int, help="覆寫所選演算法 YAML 的訓練步數")
    parser.add_argument("--tensorboard", action="store_true", help="額外寫入 TensorBoard 日誌")
    args = parser.parse_args()

    selected = ("ppo", "sac") if args.algorithm == "both" else (args.algorithm,)
    supplied = {"ppo": args.ppo_config, "sac": args.sac_config}
    if any(path is not None and name not in selected for name, path in supplied.items()):
        parser.error("僅能指定所選演算法的設定檔")
    if args.agent_config is not None:
        if len(selected) != 1 or supplied[selected[0]] is not None:
            parser.error("--agent-config 須搭配單一 --algorithm，且不可同時指定該演算法的設定檔")
        supplied[selected[0]] = args.agent_config
    agent_configs = {name: supplied[name] or configs / f"{name}.yaml" for name in selected}

    from pairs_trading.pipeline.runner import ExperimentError, run_experiment

    try:
        manifest = run_experiment(
            args.data_config, args.environment_config, args.baseline_config, args.output,
            agent_configs=agent_configs, seed=args.seed, total_timesteps=args.timesteps,
            tensorboard=args.tensorboard,
        )
    except (ExperimentError, OSError, ValueError) as error:
        parser.error(str(error))
    print(f"實驗完成。執行紀錄與輸出索引：{manifest}")


if __name__ == "__main__":
    main()

# Featured V2.0 架構

專案以 `src/pairs_trading/` 為正式 Python 套件。四個 CLI 可分段執行資料準備、訓練及回測，也可由 `run_experiment.py` 執行完整流程。

| 子套件 | 職責 |
|---|---|
| `data` | 價格收集與 CSV 匯入、配對選擇、特徵計算、時序切分與資料契約 |
| `environment` | 接收已準備資料，模擬持倉、損益與成本 |
| `agents` | 建立 PPO／SAC，訓練並用 Validation 選模 |
| `evaluation` | 用 Test 回測策略，計算指標並輸出報表 |
| `pipeline` | 串接資料準備、訓練與獨立評估 |
| `utils` | 共用工具的套件入口 |

```text
Featured/
├── README.md、pyproject.toml、.gitignore
├── configs/
│   ├── baseline.yaml
│   ├── data.yaml
│   ├── environment.yaml
│   ├── ppo.yaml
│   └── sac.yaml
├── examples/
│   ├── baseline.yaml
│   ├── ppo.yaml
│   ├── sac.yaml
│   ├── sample_pair.csv
│   └── sample_pair.yaml
├── scripts/
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   └── run_experiment.py
├── src/pairs_trading/
│   ├── __init__.py
│   ├── data/
│   │   └── __init__.py、collector.py、features.py、pair_selector.py、preprocessing.py、schemas.py
│   ├── environment/
│   │   └── __init__.py、trading_env.py
│   ├── agents/
│   │   └── __init__.py、factory.py、trainer.py
│   ├── evaluation/
│   │   └── __init__.py、backtester.py、baseline.py、metrics.py、reporting.py
│   ├── pipeline/
│   │   └── __init__.py、runner.py
│   └── utils/
│       └── __init__.py
├── tests/
│   └── test_cli.py、test_config.py、test_data_pipeline.py、test_evaluation.py、
│       test_import.py、test_pipeline.py、test_trading_env.py、test_trainer.py
├── docs/
│   └── architecture.md、design_decisions.md、implementation_checklist.md
├── data/
│   ├── raw/legacy/
│   ├── configs/
│   └── processed/
└── results/
```

`data/` 與 `results/` 是由 Git 忽略的本機資料與輸出目錄。`examples/` 的合成行情可用來離線驗證完整流程。

## 資料流

1. `collector.py` 讀取 CSV 或下載日行情，交由 `schemas.py` 驗證。
2. `pair_selector.py` 對齊配對股票的共同交易日。`preprocessing.py` 按日期切分後，把 Train 交給配對模組估計 OLS 與診斷統計。
3. `features.py` 使用固定係數與每列當時可知的資料建構特徵。`preprocessing.py` 去除暖機列，再用 Train 擬合 scaler。
4. `PreparedDataset` 保存 `dates`、`raw_spread`、`obs_matrix`、`obs_columns`、`split`、`metadata`。CLI 輸出含三個 split 的單一 NPZ，`metadata` 是 JSON 字串。
5. 使用 `load_dataset(path)` 讀回 NPZ，接著用 `select_split(dataset, "train")` 取得單一 `PreparedSplit`。可以用同樣方式選取 `validation` 或 `test`。直接使用記憶體內的 `PreparedDataset` 時，從 `select_split` 開始。
6. 使用 `PairsTradingEnv.from_config(data, "configs/environment.yaml")` 建立環境。環境以 `raw_spread` 計算損益，以 `obs_matrix` 與目前持倉組成觀測。每個 episode 產生 N−1 筆交易紀錄。
7. `scripts/train.py` 呼叫 `agents/trainer.py`。Trainer 使用相同設定分別建立 Train 與 Validation 的 `PairsTradingEnv`，各自包裝 `Monitor`，再把 Train 交給 `agents/factory.py` 建立 PPO 或 SAC。
8. SB3 `EvalCallback` 在 Validation 回放並保存最佳模型。Trainer 儲存最終模型、訓練紀錄及資料與設定資訊。Test 保留給後續的獨立評估。
9. `scripts/evaluate.py` 接上 `evaluation/backtester.py`。評估從 NPZ 選取 Test，使用共用環境重播 PPO、SAC 或 Z-score 基準策略。每個策略有獨立環境，模型只呼叫 deterministic prediction，`baseline.py` 用已保存的 scaler 係數還原 Z-score。
10. `metrics.py` 統一計算價差損益指標，`reporting.py` 保存單次回測並檢查比較的日期、價差路徑與環境設定。交易 CSV 沿用 Phase 3 欄位，附加 `EpisodeDone`；曲線 CSV 包含日期、累積價差淨損益與當期回撤。

## 整合流程

```mermaid
flowchart LR
    source["資料 YAML 與行情"] --> prepare["共用資料準備"]
    prepare --> dataset["prepared/dataset.npz"]
    dataset --> train["Train 更新權重"]
    train --> validation["Validation 選模"]
    validation --> best["best_model.zip"]
    dataset --> test["獨立 Test"]
    best --> test
    baseline["Z-score 設定"] --> test
    test --> reports["等條件回測與報表"]
```

`pipeline/runner.py` 與 `scripts/prepare_data.py` 共用 YAML 資料準備介面。Runner 保存一份 NPZ，將同一路徑和環境設定交給既有 Trainer 與回測模組。Trainer 只建立 Train、Validation 環境。回測從同一份 NPZ 選出 Test，在一致的環境設定中執行匯出的 checkpoint 與基準策略。

根層執行清單連結原始設定、快照、模型清單、checkpoint 及評估報告。資料設定的相對行情路徑仍以原始 YAML 所在目錄解析。模型原有的訓練日誌保留在 `models/<algorithm>/logs/`。完成狀態或失敗階段記錄於根層 `run_config.json`，以便從部分執行結果定位問題。只有兩種代理均訓練時才輸出三方 `comparison.csv`。

各階段驗收與發布前檢查見 [實作與發布檢查表](implementation_checklist.md)。

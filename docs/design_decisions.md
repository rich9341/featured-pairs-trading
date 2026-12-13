# 設計決策

## Phase 1

- 套件名稱為 `featured-pairs-trading`，匯入名稱為 `pairs_trading`。採 setuptools 的 src layout，Python 下限為 3.10，對應現有開發環境。執行依賴由 pip 依套件與 Python 版本的相容條件解析，pytest 放在 `dev` extra。
- 資料範本採本機 CSV，`data/raw/prices.csv` 為預留路徑。股票配對示例為 `1219.TW`、`1626.TW`，預設時序切分為 70%／15%／15%，Z-score 視窗為 40、60、120 個觀測期。
- 環境設定的持倉範圍為 −1 至 1，成本率為 0.0001。後續將依持倉絕對變動量扣成本，損益採簡化價差單位。
- PPO 與 SAC 的 YAML 都使用 seed 0、10,000 步與 0.0003 的學習率，作為可調整的起點。PPO 採 512 步 rollout、batch 64、兩層各 64 個單元。SAC 採 100,000 筆 replay buffer、累積 1,000 步後開始學習、batch 256、兩層各 256 個單元。這些值尚未經訓練或績效驗證。
- CLI 以 Python 標準函式庫解析參數。Phase 1 的有效工作指令以狀態碼 2 回報功能尚未實作。`--help` 可獨立執行，YAML 由測試讀取以驗證初始設定。

## Phase 2

- CSV 與 Yahoo 日行情共用日期、股票代號與 OHLCV 驗證。以共同交易日內連接兩腿，缺少另一腿的日期不補值。舊 combined CSV 使用個別股票的 OHLC，舊 spread 和 Z-score 不納入。舊檔缺少成交量時保留缺值，成交量目前不參與特徵。
- 由 YAML 指定單一有方向的配對。Pearson 以 Train 的相鄰觀測報酬計算，Engle–Granger 用 Train 的對數收盤價，含截距並以 AIC 選 lag。兩者作為診斷，不用 p-value 自動淘汰配對。無法定義的診斷值在 JSON 記為 `null`。OLS 含截距，使用至少 8 個 Train 觀測。
- 以共同交易日先切分，再用 Train 估計 `alpha`、`beta`。此組固定係數用於全時段，價差為 `log(P_A) - (alpha + beta * log(P_B))`。Train 內各日期使用同一套訓練期係數，未採用逐日重新估計。
- Z-score 使用包含當日的完整尾端視窗及樣本標準差。暖機完成後，標準差小於等於 `1e-12` 的視窗回傳 Z-score 0。Momentum 使用相隔指定觀測期的收盤價變動比例。HLC 統計包含 rolling 最高價、最低價與平均收盤價。
- 只移除序列開頭的暖機列。Validation 和 Test 的初期視窗可以使用先前已發生的行情；原先切分邊界保留。每段至少需留 2 筆。Scaler 僅擬合暖機後的 Train，`raw_spread` 保留未標準化的對數價差。
- Phase 3 應先選定單一 split，再以序列內相鄰日期的 `raw_spread` 差值計價。切分邊界的前一日歷史可供特徵運算，但交易 episode 不跨切分邊界。日期可能有休市或兩腿無共同報價形成的間隔。

## Phase 3

- 沿用 Phase 2 的單一多 split NPZ 格式。載入後先選一個 split，環境使用已標準化的特徵與未標準化的價差。每次 reset 從該 split 第一筆開始，持倉歸零，並清空本集交易紀錄。
- 在時間 t 觀察截至該日收盤的市場特徵與原持倉，裁切目標持倉後，以新持倉乘上 t 到 t+1 的價差增量計算毛損益。交易成本為 `(tcost_bp / 10000) × abs(PositionAfter − PositionBefore)`。Reward 等於扣除成本後的淨損益。
- `configs/environment.yaml` 以 `max_position` 定義對稱持倉範圍，以 `tcost_bp` 定義成本。預設 1 bp 與最大持倉 1.0，等同 Phase 1 的數值。交易紀錄的 `Action` 為 Agent 輸出的原始值，`PositionAfter` 為裁切後的實際目標持倉。
- N 筆觀測恰有 N−1 步。最後一步在 split 的最後一筆觀測結束，設定 `terminated=True`。環境本身沒有額外步數上限，`truncated=False`。期末保留持倉，不另外強制平倉或扣平倉成本。
- 本模型在使用當期收盤資訊決策後，以同一時點建立模擬持倉。這是簡化的對數價差計價假設。實際可執行成交價與資金報酬率須另定義成交時點、雙腿部位、資本與費用。

## Phase 4

- PPO 與 SAC 共用一份環境設定及市場觀測欄位。Factory 使用 SB3 的 CPU MLP policy，接受 YAML 指定的演算法參數與網路結構。網路可用隱藏層寬度列表或 actor／critic 各自的列表，PPO 使用 `pi/vf`，SAC 使用 `pi/qf`。
- Train 用於收集交易經驗及更新權重，Validation 只用於模型選擇。Test 隨 NPZ 一起通過契約驗證，但 Trainer 不為其建立環境，也不計算其績效。Validation 不足時由資料契約拒絕執行。
- `eval_freq` 為以環境步數計的目標評估間隔，預設 1,000。到達間隔後，在下一個可用的已更新 checkpoint 評估。PPO 以 rollout 為更新單位，因此實際評估時間可晚於設定間隔。最後一次更新完成後必定評估，短跑也能產生最佳模型。
- 每次以 deterministic policy 回放同一個完整 Validation episode，平均 episode Reward 因此等於該次回放的累計價差淨損益。相同歷史路徑的重跑不構成獨立市場樣本。Reward 嚴格改善時才替換 `best_model.zip`，平手保留較早 checkpoint。`final_model.zip` 保存最後更新的權重。
- 每個 run 使用全新目錄。`run_config.json` 保存使用的設定、資料來源與欄位、套件版本、seed、要求及實際步數、選模紀錄與輸出相對路徑。CSV 記錄訓練進度，TensorBoard 可選。這些輸出供重新載入與預測，SAC replay buffer 不隨本階段一同保存。

## Phase 5

- 回測只執行 Test 的單一路徑，使用 Phase 3 同一套交易環境。指定模型目錄時讀取 Validation 選出的 `best_model.zip`；可明確指定最終模型，三路比較時 PPO 和 SAC 須採同一政策。若有 Phase 4 訓練清單，會核對演算法、觀測欄順序與已擬合資料的中繼資訊。缺少清單的獨立 checkpoint 僅可驗證模型的觀測與動作空間，資料來源須由使用者核對。
- Phase 2 NPZ 的 `obs_matrix` 由 Train scaler 標準化。Z-score 基準策略以 `stored × scale + mean` 逆轉對應特徵，沿用既有 NPZ。欄位缺少、尺度非正或中繼資訊無效時拒絕回測。高於正向進場門檻時持有最大負向部位，低於負向門檻時持有最大正向部位；絕對值落在出場門檻內（含邊界）時歸零，其餘維持前一部位。遇到相反的進場訊號可直接反手。
- 正式範本使用 `z40`、進場 2.0、出場 0.5。合成範例的 `z5` 視窗含當前觀測且以樣本標準差計算，絕對值上限約 1.79，因此示範的進場門檻設為 1.25。這些門檻在回測前設定。
- Total PnL 為所有 step 的 `NetPnL` 總和。Mean Step PnL 是同一序列的平均，標準差使用樣本標準差（ddof=1）。Sharpe-like 為平均除以上述標準差，未年化、未扣無風險利率，標準差為零或樣本不足時 CSV 留空。
- 累積價差淨損益從首日的零開始，每步在 `NextDate` 加入該段淨損益。Maximum Drawdown 為累積序列從歷史高點的最大下跌幅度，記為非負的對數價差量。Win Rate 為淨損益嚴格為正的步數除以全部步數，包含持平步在分母。
- Total Turnover 為各步絕對持倉變化的總和，Position Changes 為變動大於零的步數，皆含首步從零調倉。Total Transaction Cost 為 Phase 3 的逐步成本總和，Episode Length 為交易紀錄列數。相較舊腳本，這些欄位清楚記錄價差單位、首步調倉與首步虧損。
- 三路比較共用一份 Test、同一份環境設定及相同價差定義。輸出前核對每列 `Date/NextDate`、前後價差與 episode 邊界。日期或協議不符時拒絕輸出比較。固定 Test 的累積對數價差損益無法直接換算為實際資金報酬率。

## Phase 6

- 分段及整合 CLI 共用一個 YAML 資料準備入口，從同一份行情生成一次 NPZ。Runner 將資料、環境及選模政策交給既有模組。Train 擬合及更新權重，Validation 選出最佳模型，Test 執行 deterministic 回測。
- 兩種代理皆執行時，PPO 和 SAC 一律用 Validation 選出的 `best_model.zip`，並與 Z-score Baseline 產生三方比較。只選一種代理時，分別保存該代理及基準策略的 Test 報告。
- 每個實驗占用一個全新目錄。根層 `run_config.json` 記錄資料來源、設定快照、階段進度、模型使用的 seed、要求及實際步數，以及 checkpoint 和評估檔的位置。原有 Trainer 與 Evaluation 樹狀結構保留，模型日誌留在各自的模型目錄。
- 任一階段失敗時，既有產物保留供查錯，根層清單記下失敗階段及原因。重新執行須指定新目錄。
- 離線範例使用少量合成資料與短步數，驗證保存、重載、獨立評估與報表一致性。固定 Test 路徑、同收盤模擬成交與對數價差損益仍是研究簡化假設。

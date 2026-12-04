# 剩餘確認項目（不阻礙 LaTeX 編譯）

Step 152 完整精度的三份 CSV 已收到、整合並完成事件層級核對，不需要再次提供。

## 可重現性選填：資料與模型不可變版本
遠端 Linux 執行：
```bash
cd /home/doralin/projects/FinRL-Trading
sha256sum outputs/mug_gnn_real/step143/rumoureval2019.tar.bz2
find ~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots -mindepth 1 -maxdepth 1 -type d -printf '%f\n' 2>/dev/null
```
若 cache 已刪除，維持當時 revision 未留存的聲明，不必重新下載。當前 cache 若存在也不一定就是訓練時版本。

## 若要求獨立重算 thread-bootstrap
提供兩組 Step 151 的 case_predictions.csv；不需要 node_predictions.csv、checkpoint 或重新訓練。現有 CSV 已足以報告原本統計結果，沒有這兩個大型檔案就不能獨立重算 thread-level CI。

## 繳交前由作者確認
確認作者姓名、系所、課程/老師要求、引用格式與 AI 協助揭露政策。本文保留主要實驗與正文中的可重現性說明，未逐一重跑所有中間實驗。

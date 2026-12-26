# PowerPrint

An AI-Based Non-Intrusive Appliance Monitoring and Intelligent Energy Waste Detection System (*The Invisible Energy Detective*).

## Verified Pipeline (Parts 0–9)
- **Environment:** Python 3.11.9 (64-bit), `.venv`, Windows 11, Git `main` (`7bb9265` baseline).
- **Dataset:** REFIT `CLEAN_House2.csv` (5,733,526 raw rows, 7.0s median interval, 28,444 `Issues` rows filtered in preprocessing).
- **Preprocessing & Features:** Chunked `60s` resampling (889,078 rows; chronological 70/15/15 split), causal features, train-only `StandardScaler` (`feature_scaler.joblib`).
- **Disaggregation Baselines:**
  - Random Forest (`max_train_rows=200000`): `Appliance1` MAE `18.84 W` (F1 `0.7334`), `Appliance2` MAE `32.192 W`, `Appliance3` MAE `41.736 W`, `Appliance8` MAE `10.201 W` (F1 `0.4411`).
  - `Seq2PointCNN` (`torch 2.16.0+cpu`, 3 epochs smoke run): `Appliance1` best `val_l1` `25.797 W`, `Appliance8` best `val_l1` `24.161 W`.
- **Anomaly Detection:** Isolation Forest (`contamination=0.03`) flagged `29/372` 6-hour test windows, all overlapping with `51` rule-based flags (unsupervised proxy evaluation).
- **Explainability:** Random Forest feature importances & anomaly evidence saved in `evaluation/results/explainability_CLEAN_House2.json` (not applied to CNN outputs).
- **Dashboard & Tests:** Local Streamlit app (`dashboard/app.py`) verified on `localhost:8501`; `pytest -v` (`5 passed`).

## Quickstart (Windows PowerShell)
```powershell
Set-Location D:\PowerPrint
.\.venv\Scripts\Activate.ps1
python -m src.environment_check
python -m pytest -v
$env:PYTHONPATH="D:\PowerPrint"
"" | python -m streamlit run dashboard\app.py --browser.gatherUsageStats false
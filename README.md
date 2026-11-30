# BSMM 8740 — CES Food-Away Spending Model with Drift Monitoring

| Item | File |
|---|---|
| Notebook (Steps 1–11) | `CES_Drift_Project.ipynb` |
| Report | `report/CES_Drift_Monitoring_Report.docx` / `.pdf` |
| Monitoring dashboard | `app.py` (Streamlit) + `.streamlit/config.toml` |
| Data / outputs | `ces.csv`, `monitoring_metrics.csv`, `model_results.json` |

## Run
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace CES_Drift_Project.ipynb   # or Run All in VS Code
python -m streamlit run app.py                                                # opens http://localhost:8501
```

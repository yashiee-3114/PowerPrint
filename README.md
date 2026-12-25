# PowerPrint

An AI-Based Non-Intrusive Appliance Monitoring and Intelligent Energy Waste Detection System (*The Invisible Energy Detective*).

## Budget & Execution Policy
- **Primary setup:** Local-first, ₹0 budget (Python 3.11.9, `.venv`, Streamlit, Scikit-learn, REFIT public dataset).
- **Overflow compute:** Temporary higher-spec machine or controlled AWS runs only for heavy training; core app remains runnable locally.

## Quickstart (Windows PowerShell)
```powershell
Set-Location D:\PowerPrint
.\.venv\Scripts\Activate.ps1
python -m src.environment_check
# Manufacturing Process Health and Operational Efficiency Analysis

## Project
Manufacturing Process Health and Operational Efficiency Analysis in 6G-Enabled Smart Factories.

## Structure
- `dataset/`: original and cleaned datasets
- `notebooks/`: data inspection, cleaning, EDA, KPI and modelling notebooks
- `src/`: reusable Python modules
- `dashboard/`: Streamlit application
- `models/`: saved models and model artifacts
- `outputs/figures/`: generated charts
- `outputs/tables/`: generated analytical tables
- `reports/research_paper/`: research paper materials
- `reports/executive_summary/`: stakeholder summary

## Setup
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset
The original uploaded dataset is stored in `dataset/Thales_Group_Manufacturing.csv`.

## Suggested workflow
1. Inspect and validate the original data.
2. Investigate repeated machine-timestamp records before removing anything.
3. Clean data and save a separate cleaned file.
4. Perform exploratory analysis and calculate documented KPIs.
5. Build and validate diagnostic/modeling components.
6. Build the Streamlit dashboard.
7. Prepare the research paper and executive summary.

Do not overwrite the original dataset. Record assumptions, thresholds and cleaning decisions.

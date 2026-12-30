# Component 02 · Experiment 05

Two independent research previews provide direct profile explanations and optional
assistance discussions. Neither produces a lending decision. Select Experiment 05
from the existing Component 02 · Inclusion page after signing in. Experiment 04
remains the default. Restart any pre-existing development process once so the
new FastAPI router is loaded. From the repository root run

```powershell
Set-Location frontend/web
npm.cmd run dev
```

Open http://localhost:5173. The research route is also available at
/assessments/current/component-02?experiment=05 after normal login.
A case and a database connection are unnecessary. Use synthetic inputs only.

## Reproduction

The raw Findex CSV and Experiment 04 local development files must be available
for research reproduction. Serving uses JSON artifacts and shared scoring code.
No Experiment 04 training is required. From the repository root

```powershell
$env:OMP_NUM_THREADS='1'
python -m scripts.financial_inclusion.experiment_05.profiling
python -m scripts.financial_inclusion.experiment_05.cohort
python -m scripts.financial_inclusion.experiment_05.train
python -m scripts.financial_inclusion.experiment_05.evaluate
python -m scripts.financial_inclusion.experiment_05.compare
python -m pytest tests/financial_inclusion/experiment_05 tests/financial_inclusion/experiment_04 tests/financial_inclusion/test_c02_ad_fastapi_draft_workflow.py tests/financial_inclusion/test_c02_stage2o_af5_versioned_assessment_api.py -k "not test_export and not test_holdout_and_shap" -q -p no:cacheprovider --tb=short
Push-Location frontend/web
npm.cmd test -- --maxWorkers=1 --minWorkers=1
npm.cmd run build
Pop-Location
python tests/financial_inclusion/experiment_05/browser.py
```

Research regeneration replaces Experiment 05 outputs. Keep selection and test
boundaries fixed. Do not optimize against the reported holdout. Only load trusted
local joblib files. Runtime imports neither the joblib classifier nor SHAP.
The browser test requires Playwright Chromium and starts a temporary loopback
server with an offline database setting. Tested with Python 3.13.7, pandas 2.3.2,
NumPy 2.3.3, SciPy 1.16.2, scikit-learn 1.7.2, SHAP 0.54.1, joblib 1.5.2 and
matplotlib 3.10.6. Use the existing web lockfile.

- backend/src/financial_inclusion/experiment_05 contains both inference paths.
- scripts/financial_inclusion/experiment_05 generates the evidence and releases.
- data/financial_inclusion/experiment_05 holds ignored respondent files and the fitted pipeline.
- outputs/financial_inclusion/experiment_05 holds aggregate evidence and portable JSON releases.
- frontend/web/src/component02/experiment_05 contains the version selector and assessment.
- tests/financial_inclusion/experiment_05 contains API and live browser checks.

See BATCH01 through BATCH05 and EXPERIMENT_COMPARISON in this directory.
Source references include the supplied 2025 microdata codebook, the methodology
document for Component 02 and the frozen Experiment 04 reports.

# Experiment 04 · Step 2 integration and validation

The existing protected /assessments/:caseId/component-02 route now renders
component02/experiment_04/Assessment.tsx. The router parameter is an applicant
reference. Only an exact match to the active reference and a connected case
list supplies the database case ID. The existing sidebar, header, progress
component, other steps, legacy inclusion pages and login remain in place.
The built SPA uses /app-assets for Vite files because the FastAPI /assets
mount already serves application media.

## Identity and recording limitation

AuthContext.tsx calls /api/banking/auth/login. The handler in routes_banking.py
checks the PostgreSQL officer record, password, role and active status, then
returns officer metadata. It issues no session cookie or signed token.
AuthContext also supports a local demo login on service unavailability and
persists the user in browser storage. The React RequireAuth guard checks that
user. The shared API client includes same-origin credentials. The /auth/me
lookup accepts X-Officer-Id, which does not establish who sent the request.

The existing get_verified_officer dependency in routes_component02.py returns
503 pending a server-verified provider. It remains mandatory. No replacement
login or trust in browser-provided identity was introduced. Restore a verified
officer dependency backed by the existing banking provider before live case
testing. Verify officer assignment, commit and audit history against a staging
database before operational use.

GET /api/component02/experiment-04/form supplies the contract. With no
connected case, the clearly labelled synthetic preview posts to /assess
without a reference. It cannot complete Step 2. With a connected case, the
page calls /cases/{case_id}/record. A failure never falls back to preview.
This route reuses the case assessment handler, checks assignment again under
a row lock and writes the FI_02 summary and audit entry in one transaction.
No raw answers or lending decisions are written. The existing read-only
/cases/{case_id}/assess remains available. Partial results produce no write.

A complete matching server receipt triggers a case refresh. Only that receipt
or a prior recorded Experiment 04 summary enables the Step 2 completion
indicator. A failed or partial reassessment does not erase a prior record.
Detailed results are transient. The saved FI_02 summary retains profile,
normalized dimension scores, action count, model version and correlation ID.

## Tests and evidence

The production build passed. Vite warned about the existing large application
bundle. React Router future flags and FastAPI startup deprecation warnings
remain. Ten frontend tests and 55 selected Python tests passed. Two tests
reading reserved records were deselected. No model or holdout changes.

The Chromium script used the built app through FastAPI TestClient, simulated
offline banking to exercise the existing local officer login, and supplied a
synthetic case listing. It used the actual Experiment 04 API for questionnaire,
scoring, four profiles, partial results and the verified-provider 503. No live
PostgreSQL login or successful live save was possible. Separate isolated tests
use a test officer dependency and mock database session to check authorization,
atomic recording, rollback and partial behavior. UI tests simulate save receipts,
including wrong-case and unconfirmed responses.

Run from the repository root with existing dependencies and Playwright Chromium.

```powershell
Push-Location frontend/web
npm.cmd run build
npm.cmd test -- --maxWorkers=1 --minWorkers=1
Pop-Location
python -m pytest tests/financial_inclusion/experiment_04 tests/financial_inclusion/test_c02_ad_fastapi_draft_workflow.py tests/financial_inclusion/test_c02_stage2o_af5_versioned_assessment_api.py -k "not test_export and not test_holdout_and_shap" -q -p no:cacheprovider --tb=short
$env:PYTHONPATH=(Get-Location).Path; python tests/financial_inclusion/experiment_04/browser_check.py
```

Browser captures are in outputs/financial_inclusion/experiment_04/batch05.
The dashboard and questionnaire show the existing application layout.
The results and partial images show unsaved synthetic previews. The recording
error demonstrates that unverified case access cannot complete the step.

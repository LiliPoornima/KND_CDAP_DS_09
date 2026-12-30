# Batch 05 · Existing FinSight integration

The existing protected Component 02 route now imports experiment_05/Page.tsx.
Its small selector defaults to Experiment 04 and passes that view through
unchanged. Experiment 05 uses the current progress bar, header, 17 original
questions, conditions, result gauges and response evidence. It adds a separate
financial institution question and an optional response for those without
that account. The two explanation panels use distinct units. The signed bars
show direction and relative magnitude. Missing dimensions remain unavailable.

The only pre-existing tracked files edited were frontend/web/src/App.tsx
and frontend/api/server.py. The latter registers a new router. Restart the
development server to load it. No login, case-management, navigation menu,
credit decision, progress persistence, database schema or Experiment 04 file
was changed. Selecting a different version resets the transient form.

## Executed checks

- Python regression selection in README: 63 passed, two prior holdout-reading
  tests deliberately deselected. Existing FastAPI startup deprecation warnings.
- Existing frontend suite: 13 passed. React Router future flag warnings.
- TypeScript and Vite production build passed. A large bundle warning remains.
- Live Chromium ran against the actual built application and new FastAPI
  process, with a deliberately unreachable database and the existing local
  demo login. The browser navigated from the dashboard to Inclusion and
  selected Experiment 05. No network interception or scoring mocks were used.
- The complete synthetic example showed five gauges, a C02-P02 profile,
  both explanations and an assistance estimate. Changing internet use caused
  abstention. A no-phone response with reported help produced a partial profile
  and direct assistance. Bank ownership hid the follow-up and prevented a
  prediction. The selector returned to Experiment 04. No case POST occurred.

See questionnaire.png and results.png in the Experiment 05 outputs directory.
The test does not validate production authentication, customer suitability or
actual assistance effectiveness. No real applicant or database is necessary.

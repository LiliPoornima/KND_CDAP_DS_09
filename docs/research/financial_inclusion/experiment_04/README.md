# Component 02 · Experiment 04 · Batch 1

On feature/C02_improvements, the existing staged scripts, direct-source experiments,
backend application and frontend dashboard use earlier contracts. Keep them isolated.
No tracked AGENTS.md or existing Experiment 04 files were found.

1. Audit the raw Findex CSV with scripts/financial_inclusion/experiment_04/foundation.py.
2. Publish one question contract from backend/src/financial_inclusion/experiment_04
   for offline preparation and frontend/financial_inclusion/experiment_04.
3. Write aggregate evidence in outputs/financial_inclusion/experiment_04 and local
   respondent files in data/financial_inclusion/experiment_04. Stop before scoring.

## Reproduce from the repository root

Use Python 3.13.7, pandas 2.3.2 and pytest with the original CSV in
data/financial_inclusion/raw. Regeneration replaces this batch's exports.

```powershell
python -m scripts.financial_inclusion.experiment_04.foundation
python -m pytest tests/financial_inclusion/experiment_04 -q -p no:cacheprovider
```

Four tests passed locally, including regeneration of split membership and comparison
of both exports to eligible rows. audit.json records source digest and runtime.
columns.csv and nonmissing_by_economy.csv cover all 199 fields. Response validation
against the supplied 2025 codebook and routing.csv concern the 17 selected items.
Read questions.json as the officer form specification generated from contract.py.
Use integer codes, display only when every show_if condition holds, clear hidden
answers and never request actual PINs. Where multiple payment methods apply,
use the account category if applicable, then cash only, otherwise other.
Constructed binary measures cannot distinguish original nonresponse from a recorded
zero. Preserve new nonresponses separately and request partial assessment.
Combined survey codes cannot be disaggregated. Missing shown responses remain
unavailable. Economy-wide absence suggests coverage differences but cannot
establish why an individual answer is missing.

## Selection and interpretation

- Connectivity separates internet reach, device and frequency. Personal phone
  ownership gates eligibility and is constant thereafter. con12 has no observations
  in 65 economies. No phone means a partial assessment.
- Access pairs account breadth with card access. account_fin and account_mob
  overlap account, with 62,166 blanks for account_mob. dig_account mixes usage
  and access. Mobile-only access may be understated by the card item.
- Usage covers purchases, bills, wages, transfers and remittances. Omit absent
  opportunities from future denominators. Merchant non-use may reflect no purchases.
  anydigpayment overlaps these activities and is zero for 549 merchant positives
  across multiple economies including VEN (44) and ZAF (39). Cause unresolved.
  Preserve the recorded item and exclude the composite.
- Safety covers lock use and independent changes. Only confirmed absence of a
  lock implies zero change capability. Scam exposure and victimization are excluded.
- Resilience covers saving, emergency difficulty and time without income.
  fin24 routes difficulty without ranking sources. Confirmed inability implies
  zero ease. Borrowing has ambiguous direction. Numeric transforms are provisional.

## Coverage and split

The 2024 survey contains 144,090 unique respondents, no duplicate rows and
18,562,961 blank cells. See funnel.csv for cumulative counts. Eligibility retained
58,525 (40.62%) from 75 of 140 economies including 672/1,000 in Sri Lanka.
Unweighted retention ranged from 34.6% in income quintile 1 to 46.5% in quintile 5.
Geographic composition and routing can confound subgroup comparisons. See
subgroups.csv and retention_by_economy.csv. Avoid population generalizations.

eligible_core.csv includes the 13 audit columns in META followed by 17 responses.
Keep demographics, weights, geography and IDs out of individual inputs.
split_manifest.csv assigns 50,000 development slots proportionally by economy
using largest remainders with ascending code ties. Within economy sort by SHA-256
of UTF-8 42:<integer ID> then ID. Reserve all other 8,525 for testing.
Both files cover the same economies. This cannot evaluate geographic transfer.
Use development.csv alone for subsequent score design and model selection.
No lending decisions follow from eligibility or inclusion gaps.

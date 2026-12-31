# Batch 02 · Independent outcome and cohort

The 2025 codebook (PDF page 8) gives asymmetric definitions for fin11_2. Code 1
reports ability to use an account independently. Code 2 reports needing help
to open one. Encode 0 and 1 respectively. The survey does not establish that
independent use and opening are exact opposites. Unknown (1,060) and refused
(196) were excluded. All observed codes occur under account_fin=0. Of 48,118
without financial institution accounts, 25,845 lack an answer. Keep these
unlabelled. All 95,972 account_fin=1 rows have a structural blank. routing.csv
records the distinction.

The raw source hash matches the Experiment 04 audit. Valid labels cover 21,017
respondents in 58 economies, including 11,076 independent and 9,941 help
responses. 3,947 have no phone. 1,361 have an account despite account_fin=0.
All these report mobile money. Page 3 includes debit cards in account_fin and
also describes constructed payment-based ownership. Zero debit-card holders
have account_fin=0. The officer question explicitly includes cards but cannot
reconstruct all survey-derived ownership. Verify uncertain ownership before use.

## Candidate review

coverage.csv gives actual code frequencies and missing counts by phone status.
The original form supplies equivalent wording and options. Predictor categories
are nominal. Code −1 means unavailable or nonresponse and −2 a structural phone
skip. Explicit no-activity codes remain separate categories. Never infer no
activity from blanks. One-hot encoders fit inside each training fold.

| Candidate | Codebook and rationale | Decision |
|---|---|---|
| con1, internet_use | p22, phone 1/2 and 3/4 nonresponse, internet 0/1 over three months | Short set captures availability |
| account | p3, any account 0/1 | Short set captures mobile-money access conditional on eligibility |
| account_mob | p3, 0/1 with 3,389 blanks | Redundant positives with account, excluded |
| merchantpay_dig | p5, card or phone purchase 0/1 | Rich set, only 390 positives and smallest global contribution |
| pay_utilities, receive_wages, receive_transfers | pp4–5, account, cash, other, no activity or unknown | Rich set, payment opportunities and channels |
| domestic_remittances | p5, account, other, none or unknown | Rich set, 53 blanks |
| saved | p4, past-year saving 0/1 | Rich set, prior financial participation |
| fin24b | p14, four buffer categories plus unknown/refusal | Rich set, context with 2,114 nonresponses before exclusions |
| con9 | p25, smartphone/basic or 8/9 nonresponse | Rich set, skip for no phone. Availability can encode survey coverage |
| fin2, account_fin | pp3,5 | Eligibility-linked, excluded from predictors |
| con12, con18, con19 | pp25–27 | Module gaps and overlap with ability to perform a task without help |
| fin24, fin24a | p14 | Additional conditional routing and potential overlap with family reliance, excluded |

Neither fin11_2 nor profile outputs, demographics, geography, IDs or weights enter
the classifier. Keep phone and internet known and at least half of remaining
applicable inputs observed in both comparisons. Seven unknown phone responses
and one other insufficient row were excluded. All 3,947 no-phone rows remained.

## Frozen boundaries

The source is independent of the complete-profile cohort. Preserve 10,754
overlapping development and 1,794 overlapping test respondents. Split new IDs
after sorting with seed 42, stratifying by target and phone group at the prior
8,525/58,525 fraction. Of new rows, 7,228 went to development and 1,233 to test.
Development totals 17,982 with five shuffled target-stratified folds. Holdout
totals 3,027 (fold −1). See cohort.json and partitions.csv. Local manifest.csv
contains ID, prior boundary, split and validation fold. assistance.csv and
metadata.csv separate predictors/target from audit metadata. Overlapping test
respondents were previously evaluated on a different task. No assistance fitting
or tuning uses their labels.

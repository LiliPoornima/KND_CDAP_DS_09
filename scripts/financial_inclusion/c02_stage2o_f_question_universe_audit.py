from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv'
REG = ROOT / 'outputs/financial_inclusion/reports/10_codebook_verification/107_stage2o_e_selected_27_feature_register.csv'
OUT = ROOT / 'outputs/financial_inclusion/reports/11_question_universe_audit'
OUT.mkdir(parents=True, exist_ok=True)

if not RAW.exists():
    raise FileNotFoundError(f'Raw dataset not found: {RAW}')
if not REG.exists():
    raise FileNotFoundError(f'Selected 27-feature register not found: {REG}')

reg = pd.read_csv(REG)
selected = reg['variable'].dropna().astype(str).tolist()
parents = ['con1','con18','con21','con24','internet_use','account_fin','fin24']
usecols = list(dict.fromkeys(['economy','wpid_random'] + selected + parents))
df = pd.read_csv(RAW, usecols=usecols, low_memory=False)

# Codebook-defined conditional universes. These are audit rules, not recoding rules.
rules = {
    'con9': ('con1', lambda s: s.eq(1), 'con1 = 1; mobile-phone owner'),
    'con12': ('con1', lambda s: s.eq(1), 'con1 = 1; mobile-phone owner'),
    'con18': ('con1', lambda s: s.eq(1), 'con1 = 1; mobile-phone owner'),
    'con21': ('con1', lambda s: s.eq(1), 'con1 = 1; mobile-phone owner'),
    'con23': ('con1', lambda s: s.eq(1), 'con1 = 1; mobile-phone owner'),
    'con19': ('con18', lambda s: s.eq(1), 'con18 = 1; phone lock/PIN/password'),
    'con22': ('con21', lambda s: s.eq(1), 'con21 = 1; received scam contact'),
    'con25': ('con24', lambda s: s.eq(2), 'con24 = 2; did not report internet use in past 7 days'),
    'con26': ('internet_use', lambda s: s.eq(1), 'internet_use = 1; used internet in past 3 months'),
    'fin3': ('account_fin', lambda s: s.eq(1), 'account_fin = 1; financial-institution account owner'),
    'fin24a': ('fin24', lambda s: s.isin([1,2,3,4,5,6]), 'fin24 = 1..6; reported a main emergency-funding source'),
}
route_rows=[]
for child,(parent,condition,rule) in rules.items():
    eligible = condition(df[parent]).fillna(False)
    observed = df[child].notna()
    dk_refused = df[child].isin([8,9,98,99])
    substantive = observed & ~dk_refused
    inside_obs = eligible & observed
    outside_obs = (~eligible) & observed
    inside_sub = eligible & substantive
    route_rows.append({
        'child_variable':child,'parent_variable':parent,'eligibility_rule':rule,
        'eligible_n':int(eligible.sum()),'observed_inside_eligible_n':int(inside_obs.sum()),
        'observed_inside_eligible_percent':round(100*inside_obs.sum()/eligible.sum(),3) if eligible.sum() else np.nan,
        'substantive_inside_eligible_n':int(inside_sub.sum()),
        'substantive_inside_eligible_percent':round(100*inside_sub.sum()/eligible.sum(),3) if eligible.sum() else np.nan,
        'valid_observations_outside_eligible_n':int(outside_obs.sum()),
        'outside_eligible_economies':int(df.loc[outside_obs,'economy'].nunique()),
        'all_observed_economies':int(df.loc[observed,'economy'].nunique()),
    })
route = pd.DataFrame(route_rows)
route.to_csv(OUT/'110_conditional_question_universe_checks.csv',index=False)

# Economy availability: counts are descriptive; zero availability is not a respondent-level No.
coverage=[]
for var in selected:
    g=df.groupby('economy',dropna=False)[var].agg(total='size',observed='count').reset_index()
    for _,r in g.iterrows():
        coverage.append({'variable':var,'economy':r['economy'],'respondents':int(r['total']),
                         'observed_n':int(r['observed']),
                         'observed_percent':round(100*r['observed']/r['total'],3) if r['total'] else np.nan})
coverage_df=pd.DataFrame(coverage)
coverage_df.to_csv(OUT/'111_selected_feature_economy_availability.csv',index=False)

# Constructed account identity check; do not alter any source values.
union=((df['account_fin'].eq(1)) | (df['account_mob'].eq(1))).astype('int8')
account_check=pd.DataFrame([{
    'check':'account == (account_fin == 1 OR account_mob == 1)',
    'rows':len(df),'disagreements':int(union.ne(df['account']).sum()),
    'result':'PASS' if union.eq(df['account']).all() else 'REVIEW'
}])
account_check.to_csv(OUT/'112_constructed_account_consistency.csv',index=False)

# Cross-tab con24/con25 exposes the small number of con25 answers outside the stated route.
pd.crosstab(df['con24'],df['con25'],dropna=False).to_csv(OUT/'113_con24_con25_routing_crosstab.csv')
# Detailed records only for the route anomaly; identifiers are not exported.
mask=(df['con24'].notna()) & (~df['con24'].eq(2)) & df['con25'].notna()
anom=df.loc[mask,['economy','con24','con25']].groupby(['economy','con24','con25']).size().reset_index(name='n')
anom.to_csv(OUT/'114_con25_outside_expected_route_by_economy.csv',index=False)

summary={
    'stage':'2O-F','source_pool':'selected 27 features only','rows_read':int(len(df)),
    'selected_feature_count':len(selected),'conditional_rules_checked':len(rules),
    'account_union_disagreements':int(union.ne(df['account']).sum()),
    'con25_observed_outside_con24_eq_2':int(mask.sum()),
    'raw_data_modified':False,'recoding':False,'imputation':False,'model_training':False,
    'output_dir':str(OUT)
}
(OUT/'115_stage2o_f_run_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

report = [
 '# Stage 2O-F — Question-universe and constructed-variable audit','',
 f"- Selected variables checked: {len(selected)}",f"- Respondents read: {len(df):,}",
 f"- Conditional question rules checked: {len(rules)}",
 f"- Account-union disagreements: {int(union.ne(df['account']).sum()):,}",
 f"- con25 observations outside con24=2: {int(mask.sum()):,}",
 '- No recoding, imputation, modelling, or raw-data modification was performed.','',
 '## Interpretation safeguards','',
 '- Observed response includes DK/refused codes; substantive response excludes codes 8/9 (and 98/99 where present).',
 '- Economy availability is reported separately from respondent eligibility.',
 '- The 152 con25 records outside con24=2 are flagged for review; they are not recoded or deleted.',
 '- The account constructed indicator is checked against the account_fin/account_mob union, not rebuilt.',
 '- This stage does not establish questionnaire fielding in every economy; the World Bank indicator-mapping document is still needed for definitive economy-level module confirmation.'
]
(OUT/'116_stage2o_f_run_report.md').write_text('\n'.join(report),encoding='utf-8')
print(json.dumps(summary,indent=2))

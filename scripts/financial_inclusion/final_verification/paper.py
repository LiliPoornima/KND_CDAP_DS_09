"""Compile verified tables without performing inference."""
from .audit import RAW, ID, A, B, DOC, O, read, pd, js
from openpyxl.styles import Font, PatternFill, Alignment

def compile_tables():
    d=pd.read_csv(RAW,index_col=ID,low_memory=False)
    rows=[]
    for name,x in [('Raw',d),('Profile',d.loc[read(A/'split_manifest.csv').index]),('Help',d.loc[read(B/'manifest.csv').index])]:
        rows.append([name,len(x),x.age.min(),x.age.max(),x.age.lt(18).sum(),
                     (x.merchantpay_dig.eq(1)&x.anydigpayment.eq(0)).sum(),
                     (x.account_fin.eq(0)&x.account.eq(1)&x.con1.eq(2)).sum()])
    pd.DataFrame(rows,columns=['sample','n','min age','max age','under 18','merchant yes aggregate no','mobile only without phone']).to_csv(O/'scope.csv',index=False)
    f=pd.read_csv(DOC/'FINAL_FEATURE_SELECTION.csv')
    f.iloc[:17][['dimension','variable','profile transformation','eligible','missing']].to_csv(O/'score_rules.csv',index=False)
    frames={p.stem:pd.read_csv(p) for p in sorted(O.glob('*.csv')) if p.stem not in ['roc','pr']}
    frames.update({p.stem:pd.read_csv(p) for p in DOC.glob('FINAL*.csv')})
    frames['validation']=pd.DataFrame([(k,str(v)) for k,v in js(O/'checks.json').items()],columns=['check','result'])
    with pd.ExcelWriter(O/'TABLES.xlsx',engine='openpyxl') as out:
        for key,df in frames.items():
            df.to_excel(out,sheet_name=key,index=False)
            ws=out.sheets[key]
            ws.freeze_panes='B2'
            ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:
                head=col[0]
                head.font=Font(color='FFFFFF',bold=True)
                head.fill=PatternFill('solid',fgColor='13566A')
                ws.column_dimensions[head.column_letter].width=min(55,max(14,max(len(str(c.value)) for c in col)+4))
                for c in col:
                    c.alignment=Alignment(wrap_text=True,vertical='center')
                    if isinstance(c.value,float):
                        c.number_format='0.00E+00' if 0<abs(c.value)<1e-5 else '0.00000'
            for i in range(1,len(df)+2):
                ws.row_dimensions[i].height=90 if key in ['profiles','score_rules','FINAL_FEATURE_SELECTION'] else 34
    out=['# Tables for the manuscript','[Full workbook including question wording, subgroups, confusion matrices and fold variation](../../../../outputs/financial_inclusion/final_verification/TABLES.xlsx)',
         'Development unless marked test. Rates are fractions except profile shares, centroid scores and gap points in the profile table. Blank entries indicate unavailable or inapplicable values. SD is across five folds. Profile precision and recall are macro averages. Assistance uses class 1.']
    def table(title,data,fmt='.4f'):
        out.extend(['## '+title,data.fillna('').to_markdown(index=False,floatfmt=fmt,disable_numparse=False)])
    for key,title in [('cohorts','Sequential filters and split branches'),('scope','Age and response scope'),('score_rules','Equal means over applicable indicators'),('distribution','Scores on the unit interval'),('correlations','Spearman correlations'),('clustering','Partition quality by method and k'),('stability','Adjusted Rand agreement'),('sensitivity','Alternative specifications'),('profiles','Profile means and support options'),('profile_counts','Profile membership by split'),('direct_checks','Exact explanation checks by ordered pair'),('direct_importance','Mean absolute contributions in squared distance units'),('target_counts','Observed responses by split')]:
        table(title,frames[key],'.3e' if key=='direct_checks' else '.5f')
    m=frames['FINAL_MODEL_COMPARISON']
    for task in ['profile','assistance']:
        chunk=m[(m.task==task)&(m.split!='OOF pooled')].dropna(axis=1,how='all')
        table(task.title()+' performance',chunk.loc[:,:'recall' if task=='profile' else 'ece'].drop(columns=['task','n']),'.6f')
    table('Selective prediction conditional on issuance or indicated filter',frames['policy'])
    table('Abstention reasons',frames['abstentions'])
    g=frames['subgroups']
    table('Retention and performance by subgroup, excluding geographic detail in workbook',g[~g.attribute.isin(['regionwb','economycode'])][['task','attribute','group','original','eligible','retention','test','issued','abstained','coverage','all_accuracy','all_balanced','issued_balanced']])
    (DOC/'PAPER_READY_TABLES.md').write_text('\n\n'.join(out).replace('Unnamed: 0','Row')+'\n',encoding='utf8')

if __name__=='__main__':
    compile_tables()

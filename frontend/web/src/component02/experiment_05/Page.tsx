import {FormEvent, useEffect, useRef, useState} from "react";
import {Link, useParams, useSearchParams} from "react-router-dom";
import AssessmentProgressBar from "../../components/AssessmentProgressBar";
import PageHeader from "../../components/PageHeader";
import {useLoanCase} from "../../context/LoanCaseContext";
import {apiGet, apiPost, ApiError} from "../../api/client";
import {CustomerAssessmentPage as Original} from "../experiment_04/Assessment";
import {Results, Result} from "../experiment_04/Results";

const base = "/api/component02/experiment-05";
type Answers = Record<string, number>;
type Field = {
  question:string; dimension:string; definition:string;
  options:Record<string,[string,string,number|null]>; show_if:Record<string,number[]>
};
type Extra = {question:string;options:Record<string,string>};
type Form = {version:string;fields:Record<string,Field>;account_fin:Extra;fin11_2:Extra};
type Explanation = {base:number;contributions:Record<string,number>;scale:string};
type Direct = Explanation & {
  margin:number;alternative:string;alternative_name:string;close:boolean;
  distances:Record<string,number>;threshold:number
};
type Combined = {
  profile:(Omit<Result,"evidence">&{direct:Direct|null;description:string|null;states:Record<string,string>})|null;
  assistance:{status:string;eligible:boolean|null;sufficient:boolean;reason:string;options:string[];
    probability:number|null;shap:(Explanation&{output:number})|null};
};
const card = "rounded-3xl border border-sky-100 bg-white p-5 shadow-sm dark:border-sky-900 dark:bg-navy-900";
const visible = (field:Field,a:Answers) => Object.entries(field.show_if).every(([k,c])=>c.includes(a[k]));

export function CustomerAssessmentPage(){
  const [params] = useSearchParams();
  const {caseId}=useParams();
  const version=params.get("experiment");
  const current=version==="04"||version==="05"?version:"primary";
  return <>
    <nav aria-label="Inclusion assessment version" className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-4 pt-5 text-sm sm:px-6 lg:px-8">
      <Link to="?" aria-current={current==="primary"?"page":undefined} className="font-bold text-blue-700 dark:text-sky-300">Inclusion assessment</Link>
      <details className="text-slate-600 dark:text-slate-300" open={current!=="primary"}>
        <summary className="cursor-pointer">Research comparison &amp; existing case recording</summary>
        <div className="mt-2 flex flex-wrap gap-4 underline">
          <Link to="?experiment=04" aria-current={current==="04"?"page":undefined}>Experiment 04 · Case recording</Link>
          <Link to="?experiment=05" aria-current={current==="05"?"page":undefined}>Experiment 05 · Both pathways</Link>
        </div>
      </details>
    </nav>
    {current==="04" ? <Original/> : <Research key={caseId+":"+current} primary={current==="primary"}/>}
  </>;
}

function Choice({label,name,options,values,change}:{
  label:string;name:string;options:Record<string,string>;values:Answers;change:(key:string,value:string)=>void
}){
  return <label className="flex min-w-0 flex-col justify-between gap-2 text-sm font-semibold">
    {label}
    <select className="w-full rounded-xl border border-slate-300 bg-slate-50 p-3 font-normal dark:border-slate-600 dark:bg-navy-950"
      name={name} value={values[name]??""} onChange={e=>change(name,e.target.value)}>
      <option value="">Unanswered</option>
      {Object.entries(options).map(([code,text])=><option key={code} value={code}>{text}</option>)}
    </select>
  </label>;
}

function Contributions({data,total,form}:{data:Explanation;total:number;form:Form}){
  const rows = Object.entries(data.contributions).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]));
  const max = Math.max(.00001,...rows.map(([,v])=>Math.abs(v)));
  return <div className="mt-4 space-y-3 text-sm">
    <p className="font-semibold">Base {data.base.toFixed(4)} · Total {total.toFixed(4)} · {data.scale}</p>
    {rows.map(([key,v])=><div key={key} className="grid items-center gap-1 sm:grid-cols-[2fr_3fr_5rem]">
      <span>{form.fields[key]?.definition||key}</span>
      <div className="relative h-3 rounded bg-slate-100 dark:bg-slate-700">
        <div className="absolute left-1/2 h-full border-l border-slate-400"/>
        <div className={"absolute h-full rounded "+(v>=0?"left-1/2 bg-teal-600":"right-1/2 bg-amber-600")}
          style={{width:Math.abs(v)*50/max+"%"}}/>
      </div>
      <strong className="text-right tabular-nums">{v>0?"+":""}{v.toFixed(4)}</strong>
    </div>)}
  </div>;
}

function Findings({data,form}:{data:Combined;form:Form}){
  const {profile:p,assistance:s}=data;
  const direct = p?.direct;
  return <section aria-label="Experiment 05 results" className="space-y-4">
    <h2 className="text-xl font-bold">01 · Financial inclusion profile</h2>
    {p ? <Results result={{...p,evidence:null}}/> : <p>Profiling is temporarily unavailable.</p>}
    {direct && <section className={card}>
      <h3 className="text-lg font-bold">Direct K-Means SHAP · {p.profile_id} vs {direct.alternative}</h3>
      <p className="my-2 text-sm">Nearest alternative · {direct.alternative_name}. Positive contributions favor the assigned profile. Negative contributions favor the alternative.</p>
      <p className="text-sm">Distances · {Object.entries(direct.distances).map(([key,v])=>key+" "+v.toFixed(3)).join(" · ")}</p>
      {direct.close && <p className="mt-3 rounded-xl bg-amber-50 p-3 text-amber-900">Close boundary. This margin falls in the lowest 5% of development margins. Review both profiles.</p>}
      <Contributions form={form} data={direct} total={direct.margin}/>
      <p className="mt-4 text-xs">The total is the alternative squared distance minus the assigned squared distance. It is not a probability.</p>
    </section>}
    <section className={card} aria-label="Banking assistance result">
      <h2 className="text-xl font-bold">02 · Banking assistance</h2>
      <p className="my-3 text-xs font-bold uppercase tracking-wide text-blue-700 dark:text-sky-300">
        {s.status==="reported"?"Applicant reported":s.status==="predicted"?"Research prediction":s.status==="abstained"?"No prediction · abstained":s.status==="ineligible"?"Not applicable":"Eligibility unknown"}
      </p>
      <p className="font-semibold">{s.reason}</p>
      {s.probability!==null && <p className="mt-2 text-sm">Estimated probability of reporting a need for help opening an account · {(100*s.probability).toFixed(1)}%. The model has modest discrimination. Confirm directly before offering help.</p>}
      {s.options.map(o=><p key={o} className="mt-3 border-l-2 border-teal-600 pl-3">{o}</p>)}
      {s.shap && <><h3 className="mt-5 font-bold">Assistance SHAP</h3>
        <p className="text-sm">Positive values raise the model’s estimate of reported help. Associations do not establish causes.</p>
        <Contributions data={s.shap} total={s.shap.output} form={form}/></>}
    </section>
  </section>;
}

const stateLabels:Record<string,string>={
  missing:"Unanswered", unknown:"Unknown", refused:"Declined", unknown_or_refused:"Unknown or declined",
  parent_unresolved:"Waiting for a preceding answer", structural_skip:"Skipped by questionnaire routing",
  structural_zero:"Skipped because the preceding answer determines the score",
  not_applicable:"Activity not applicable"
};

function Profile({data:p,form}:{data:NonNullable<Combined["profile"]>;form:Form}){
  const dimensions=[...new Set(Object.values(form.fields).map(f=>f.dimension))];
  const ordered=Object.fromEntries(dimensions.map(d=>[d,p.dimensions[d]]));
  const direct=p.direct;
  const noPhone=p.states.con9==="structural_skip" && p.states.con1==="valid";
  const partialReason=noPhone
    ?"Without a personal mobile phone, Digital Connectivity and Digital Safety cannot be fully assessed. All five scores are needed to assign a profile. Available scores and gaps are shown below."
    :"A profile requires all five scores. Review the response details below for unavailable items. Missing responses do not count as zero.";
  const effects=Object.entries(direct?.contributions??{}).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]));
  const strongest=effects.filter(([,v])=>v>0).slice(0,2).map(([key])=>key);
  return <Results result={{...p,dimensions:ordered,evidence:null}} description={p.description??partialReason}>
    {direct && <section className={card}>
      <h2 className="text-lg font-bold">Why this profile fits</h2>
      {direct.close && <p className="my-3 rounded-xl bg-amber-50 p-3 text-amber-950">
        Close profile boundary. The two nearest profiles are unusually close. Review both with the applicant before suggesting support.</p>}
      <p className="mt-2 text-sm">The five scores together are closest to <strong>{p.profile_name}</strong>.
        The next closest profile is <strong>{direct.alternative_name}</strong>.</p>
      {strongest.length>0 && <p className="mt-2 text-sm">Compared with the development average, the strongest support for this match comes from {strongest.join(" and ")}.</p>}
      <h3 className="mt-5 font-semibold">Direct K-Means SHAP</h3>
      <p className="mt-1 text-sm">Each bar shows how an answer group shifts the comparison from the development average. Longer bars indicate a larger influence.</p>
      {effects.map(([key,v])=><div key={key} className="mt-3 grid items-center gap-2 text-sm sm:grid-cols-[13rem_1fr_11rem]">
        <span className="font-semibold">{key}</span>
        <div className="h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-700">
          <div className={"h-full rounded-full "+(v>0?"bg-teal-600":"bg-amber-600")}
            style={{width:100*Math.abs(v)/(Math.abs(effects[0][1])||1)+"%"}}/>
        </div>
        <span>{v===0?"Neutral":v>0?"Supports this profile":"Favors alternative"}</span>
      </div>)}
      <details className="mt-5 border-t border-slate-200 pt-3 text-sm">
        <summary className="cursor-pointer font-semibold">Technical details and signed contributions</summary>
        <p className="mt-3">Distances · {Object.entries(direct.distances).map(([key,v])=>key+" "+v.toFixed(4)).join(" · ")}</p>
        <Contributions form={form} data={direct} total={direct.margin}/>
        <p className="mt-3">The margin equals the alternative squared distance minus the assigned squared distance. Values at or below {direct.threshold.toFixed(4)} indicate a close boundary. The margin is not a probability.</p>
      </details>
    </section>}
    {!direct && <section className={card}>
      <h2 className="text-lg font-bold">Partial assessment · Response details</h2>
      {Object.entries(stateLabels).map(([state,label])=>{
        const items=Object.keys(form.fields).filter(k=>p.states[k]===state);
        return items.length>0 && <p key={state} className="mt-3 text-sm"><strong>{label}</strong> · {items.map(k=>form.fields[k].definition).join(" · ")}</p>;
      })}
    </section>}
  </Results>;
}

function Research({primary}:{primary:boolean}){
  const {caseId}=useParams();
  const {loanCase,casesList,dbStatus}=useLoanCase();
  const active=dbStatus?.connected && caseId===loanCase.applicantReference
    ? casesList.find(c=>c.applicant_reference===caseId) : undefined;
  const previous=active?.assessments?.FI_02?.payload;
  const recorded=Boolean(active?.case_id && previous?.experiment==="04" && previous.assessmentId);
  const [form,setForm]=useState<Form>();
  const [values,setValues]=useState<Answers>({});
  const [error,setError]=useState("");
  const [busy,setBusy]=useState(false);
  const [attempt,retry]=useState(0);
  const [result,setResult]=useState<Combined>();
  const target=useRef<HTMLDivElement>(null);
  useEffect(()=>{
    let live=true;
    setError("");
    apiGet<Form>(base+"/form",{Accept:"application/json"}).then(f=>{
      if(f.version!=="05.1"||Object.keys(f.fields).length!==17) throw Error();
      if(live)setForm(f);
    }).catch(()=>{if(live)setError("Experiment 05 is unavailable. Check that FastAPI has restarted with the new route.");});
    return ()=>{live=false;};
  },[attempt]);
  useEffect(()=>{if(result)target.current?.focus();},[result]);
  const fields=Object.entries(form?.fields||{});
  function change(key:string,value:string){
    const next={...values};
    if(value==="")delete next[key];else next[key]=Number(value);
    for(const [k,f] of fields)if(!visible(f,next))delete next[k];
    if(next.account_fin!==0)delete next.fin11_2;
    setValues(next);setError("");setResult(undefined);
  }
  async function submit(e:FormEvent){
    e.preventDefault();
    if(!form||busy)return;
    const {account_fin,fin11_2,...answers}=values;
    setBusy(true);setError("");setResult(undefined);
    try{
      const data=await apiPost<Combined>(base+"/assess",{version:form.version,answers,account_fin,fin11_2});
      if(primary && !data.profile)throw Error();
      setResult(data);
    }catch(err){
      setError(err instanceof ApiError && err.status===422
        ? primary ? "Check the account and debit card answers for consistency, then review the related questions." : err.message
        : "Could not calculate this preview. Check the assessment service.");
    }finally{setBusy(false);}
  }
  return <div className="mx-auto max-w-7xl space-y-5 px-4 py-5 text-slate-900 sm:px-6 lg:px-8 dark:text-white">
    <AssessmentProgressBar currentStep={2} step2CompletedOverride={primary?recorded:undefined}/>
    <PageHeader eyebrow={primary?"Component 02 · Financial inclusion":"Component 02 · Experiment 05"} title="Customer Financial Inclusion Assessment"
      subtitle="Research preview only. Use synthetic answers. No loan record or workflow progress will change."/>
    {primary && <div className="flex flex-wrap items-center justify-between gap-3 text-sm font-bold">
      <Link className="text-blue-800 dark:text-sky-200" to="/applicant-assessment?flow=assessment">← Back to Step 1</Link>
      {recorded ? <Link to="/financial-wellbeing?flow=assessment">Continue to Step 3 →</Link> :
        active?.case_id ? <Link to="?experiment=04">Open verified Step 2 recording</Link> :
        <span aria-disabled="true" className="rounded-xl bg-slate-200 px-4 py-2 text-slate-600">Complete Step 2 assessment</span>}
    </div>}
    {!form && !error && <p>Loading questions…</p>}
    {form && <form onSubmit={submit} className="space-y-4">
      <p className="text-sm">{primary?"Answer what you can. Follow-up questions appear when relevant. You can preview a partial assessment.":"Either section can be assessed separately."} Never enter a PIN or customer identifier.</p>
      {[...new Set(fields.map(([,f])=>f.dimension))].map(d=><fieldset key={d} disabled={busy} className={card}>
        <h2 className="mb-4 text-lg font-bold">{d}</h2>
        <div className="grid gap-5 md:grid-cols-2">
          {fields.filter(([,f])=>f.dimension===d && visible(f,values)).map(([k,f])=>
            <Choice key={k} name={k} label={f.question} values={values} change={change}
              options={Object.fromEntries(Object.entries(f.options).map(([c,v])=>[c,v[0]]))}/>)}
          {!fields.some(([,f])=>f.dimension===d && visible(f,values)) && <p>These questions apply to phone owners.</p>}
        </div>
      </fieldset>)}
      {!primary && <fieldset disabled={busy} className={card}>
        <h2 className="mb-4 text-lg font-bold">Banking assistance</h2>
        <div className="grid gap-5 md:grid-cols-2">
          <Choice name="account_fin" label={form.account_fin.question} options={form.account_fin.options} values={values} change={change}/>
          {values.account_fin===0 && <Choice name="fin11_2" label={form.fin11_2.question} options={form.fin11_2.options} values={values} change={change}/>}
        </div>
      </fieldset>}
      <button disabled={busy||!Object.keys(values).length} className="rounded-xl bg-blue-700 px-5 py-3 font-bold text-white disabled:opacity-50">
        {busy?"Calculating…":primary?"Preview inclusion assessment":"Preview both pathways"}</button>
    </form>}
    {error && <p role="alert">{error} {!form && <button onClick={()=>retry(attempt+1)}>Retry</button>}</p>}
    {result && form && <div tabIndex={-1} ref={target} className="scroll-mt-24 outline-none">
      {primary && result.profile ? <Profile data={result.profile} form={form}/> : <Findings data={result} form={form}/>}
    </div>}
  </div>;
}

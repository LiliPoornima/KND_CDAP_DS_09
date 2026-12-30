import {FormEvent, useEffect, useRef, useState} from "react";
import {Link, useSearchParams} from "react-router-dom";
import AssessmentProgressBar from "../../components/AssessmentProgressBar";
import PageHeader from "../../components/PageHeader";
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
  profile:(Omit<Result,"evidence">&{direct:Direct|null})|null;
  assistance:{status:string;eligible:boolean|null;sufficient:boolean;reason:string;options:string[];
    probability:number|null;shap:(Explanation&{output:number})|null};
};
const card = "rounded-3xl border border-sky-100 bg-white p-5 shadow-sm dark:border-sky-900 dark:bg-navy-900";
const visible = (field:Field,a:Answers) => Object.entries(field.show_if).every(([k,c])=>c.includes(a[k]));

export function CustomerAssessmentPage(){
  const [params] = useSearchParams();
  const current = params.get("experiment")==="05";
  return <>
    <nav aria-label="Inclusion assessment version" className="mx-auto flex max-w-7xl gap-2 px-4 pt-5 sm:px-6 lg:px-8">
      {["04","05"].map(v=><Link key={v} to={"?experiment="+v}
        aria-current={(v==="05")===current ? "page":undefined}
        className={`rounded-xl px-4 py-2 text-sm font-bold ${(v==="05")===current?"bg-blue-700 text-white":"bg-sky-100 text-blue-800"}`}>
        Experiment {v}</Link>)}
    </nav>
    {current ? <Research/> : <Original/>}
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

function Research(){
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
      setResult(await apiPost<Combined>(base+"/assess",{version:form.version,answers,account_fin,fin11_2}));
    }catch(err){
      setError(err instanceof ApiError && err.status===422 ? err.message : "Could not calculate this preview. Check the assessment service.");
    }finally{setBusy(false);}
  }
  return <div className="mx-auto max-w-7xl space-y-5 px-4 py-5 text-slate-900 sm:px-6 lg:px-8 dark:text-white">
    <AssessmentProgressBar currentStep={2}/>
    <PageHeader eyebrow="Component 02 · Experiment 05" title="Customer Financial Inclusion Assessment"
      subtitle="Research preview only. Use synthetic answers. No loan record or workflow progress will change."/>
    {!form && !error && <p>Loading questions…</p>}
    {form && <form onSubmit={submit} className="space-y-4">
      <p className="text-sm">Leave unavailable responses blank. Never enter a PIN or customer identifier. Either section can be assessed separately.</p>
      {[...new Set(fields.map(([,f])=>f.dimension))].map(d=><fieldset key={d} disabled={busy} className={card}>
        <h2 className="mb-4 text-lg font-bold">{d}</h2>
        <div className="grid gap-5 md:grid-cols-2">
          {fields.filter(([,f])=>f.dimension===d && visible(f,values)).map(([k,f])=>
            <Choice key={k} name={k} label={f.question} values={values} change={change}
              options={Object.fromEntries(Object.entries(f.options).map(([c,v])=>[c,v[0]]))}/>)}
          {!fields.some(([,f])=>f.dimension===d && visible(f,values)) && <p>These questions apply to phone owners.</p>}
        </div>
      </fieldset>)}
      <fieldset disabled={busy} className={card}>
        <h2 className="mb-4 text-lg font-bold">Banking assistance</h2>
        <div className="grid gap-5 md:grid-cols-2">
          <Choice name="account_fin" label={form.account_fin.question} options={form.account_fin.options} values={values} change={change}/>
          {values.account_fin===0 && <Choice name="fin11_2" label={form.fin11_2.question} options={form.fin11_2.options} values={values} change={change}/>}
        </div>
      </fieldset>
      <button disabled={busy||!Object.keys(values).length} className="rounded-xl bg-blue-700 px-5 py-3 font-bold text-white disabled:opacity-50">
        {busy?"Calculating…":"Preview both pathways"}</button>
    </form>}
    {error && <p role="alert">{error} {!form && <button onClick={()=>retry(attempt+1)}>Retry</button>}</p>}
    {result && form && <div tabIndex={-1} ref={target} className="scroll-mt-24 outline-none"><Findings data={result} form={form}/></div>}
  </div>;
}

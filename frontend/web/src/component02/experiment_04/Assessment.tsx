import { FormEvent, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowRight, Landmark, ShieldCheck, Signal, Wallet, Coins } from "lucide-react";
import { ApiError, apiPost } from "../../api/client";
import { researchRequest } from "./researchApi";
import AssessmentProgressBar from "../../components/AssessmentProgressBar";
import PageHeader from "../../components/PageHeader";
import { useLoanCase } from "../../context/LoanCaseContext";
import { Results, Result } from "./Results";

const base = "/api/component02/experiment-04";
const icons = [Signal, Landmark, Wallet, ShieldCheck, Coins];
type Field = {
  dimension: string; question: string; options: Record<string, [string,string,number|null]>;
  show_if: Record<string, number[]>;
};
type Schema = {version:string; fields:Record<string,Field>};
const formPath = base + "/form";
const retryDelays = [500, 1000, 2000, 3000, 3000, 3000, 3000];
type Answers = Record<string,number>;
const visible = (f:Field, answers:Answers) =>
  Object.entries(f.show_if).every(([key,codes]) => codes.includes(answers[key]));

export function CustomerAssessmentPage() {
  const { caseId = "" } = useParams();
  const {loanCase, casesList, dbStatus} = useLoanCase();
  const active = caseId === loanCase.applicantReference;
  const current = active && dbStatus?.connected
    ? casesList.find(c => c.applicant_reference === caseId) : undefined;
  return <Assessment key={[caseId, loanCase.applicantReference].join("/")}
    reference={caseId} id={current?.case_id} name={current?.applicant_name}
    previous={current?.assessments?.FI_02?.payload} />;
}

function Assessment({reference, id, name, previous}:{
  reference:string; id?:number; name?:string|null;
  previous?:{experiment?:string; profileName?:string; assessmentId?:string}
}) {
  const {refreshDatabaseState} = useLoanCase();
  const [schema,setSchema] = useState<Schema>();
  const [answers,setAnswers] = useState<Answers>({});
  const [error,setError] = useState("");
  const [loading,setLoading] = useState(true);
  const [retrying,setRetrying] = useState(false);
  const [busy,setBusy] = useState(false);
  const [attempt,retry] = useState(0);
  const [result,setResult] = useState<Result>();
  const [saved,setSaved] = useState("");
  const [recordFor,setRecordFor] = useState<number>();
  const recording = Boolean(id && id === recordFor);
  const results = useRef<HTMLDivElement>(null);
  const mounted = useRef(false);
  useEffect(() => {
    let live = true;
    let timer: number | undefined;
    mounted.current = true;
    setLoading(true);
    setRetrying(false);
    setError("");
    async function loadForm(index: number) {
      try {
        const data = await researchRequest<Schema>("form");
        if (!live) return;
        if (data?.version !== "04.1" || !data.fields || Object.keys(data.fields).length !== 17) {
          setError("Unexpected questionnaire. Expected version 04.1 with 17 fields. Check the running API version.");
        } else {
          setSchema(data);
        }
      } catch (err) {
        if (!live) return;
        const status = err instanceof ApiError ? err.status : undefined;
        // Vite can accept requests before uvicorn finishes application startup.
        const transient = err instanceof TypeError || [500,502,503,504].includes(status ?? 0);
        if (transient && index < retryDelays.length) {
          setRetrying(true);
          timer = window.setTimeout(() => loadForm(index + 1), retryDelays[index]);
          return;
        }
        const reason = status ? "HTTP " + status : err instanceof SyntaxError ? err.message : "network error";
        setError(`Questionnaire unavailable (${reason}) at ${formPath}. Check FastAPI on port 8000 and retry.`);
      }
      if (live) setLoading(false);
    }
    void loadForm(0);
    return () => { live = false; mounted.current = false; window.clearTimeout(timer); };
  },[attempt]);
  useEffect(() => { if (result) results.current?.focus(); },[result]);

  const fields = Object.entries(schema?.fields || {});
  const shown = fields.filter(([,f]) => visible(f,answers));
  const dimensions = [...new Set(fields.map(([,f]) => f.dimension))];
  const recorded = Boolean(id && (saved || (previous?.experiment === "04" && previous.assessmentId)));
  const conflict = answers.account === 0 && answers.fin2 === 1;

  function change(key:string, value:string) {
    const next = {...answers};
    if (value === "") delete next[key]; else next[key] = Number(value);
    for (const [k,f] of fields) if (!visible(f,next)) delete next[k];
    setAnswers(next);
    setResult(undefined);
    setError("");
  }

  async function submit(event:FormEvent) {
    event.preventDefault();
    if (!schema || busy || conflict || (recordFor && !recording)) return;
    setBusy(true);
    setError("");
    setResult(undefined);
    try {
      const payload = {scoring_schema_version:schema.version,answers};
      const data = recording
        ? await apiPost<Result>(base+"/cases/"+id+"/record",payload)
        : await researchRequest<Result>("assess",payload);
      if (!mounted.current) return;
      if (!["complete","partial"].includes(data.status) || !data.dimensions ||
          (recording && data.case_id !== id)) throw Error();
      if (recording && data.status === "complete") {
        if (data.recorded !== true || !data.profile_id || !data.assessment_id) throw Error();
        setSaved(data.profile_name!);
        await refreshDatabaseState(reference);
      }
      setResult(data);
    } catch (err) {
      const code = err instanceof ApiError ? err.status : 0;
      setError(!recording ? (err instanceof SyntaxError ? err.message : "Research assessment unavailable. Check FastAPI on port 8000.")
        : code === 503 ? "Recording unavailable. The server could not verify the officer or save this case. Step 2 has not been confirmed."
        : code === 403 || code === 401 ? "You do not have verified access to this case."
        : code === 422 ? "Check the selected answers and their related questions."
        : "Assessment could not be confirmed. Check the connection and case history before retrying.");
    } finally { setBusy(false); }
  }

  return <div className="mx-auto max-w-7xl space-y-5 px-4 py-5 text-slate-900 sm:px-6 lg:px-8 lg:py-7 dark:text-white">
    <AssessmentProgressBar currentStep={2} step2CompletedOverride={recorded}/>
    <PageHeader eyebrow="Component 02 · Step 2" title="Customer Financial Inclusion Assessment"
      subtitle="Review access, digital habits and financial resilience. This assessment supports the applicant and does not determine loan approval."/>
    <div className="flex flex-wrap justify-between gap-3 text-sm font-bold">
      <Link className="rounded-xl border border-sky-200 px-4 py-2 text-blue-800 dark:text-sky-200" to="/applicant-assessment?flow=assessment">← Back to Step 1</Link>
      {!recorded && <span aria-disabled="true" className="rounded-xl bg-slate-200 px-4 py-2 text-slate-600">Complete Step 2 assessment</span>}
    </div>
      <div className="rounded-2xl border border-sky-100 bg-white p-5 text-sm shadow-sm dark:border-sky-900 dark:bg-navy-900">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <strong>{reference} · {recording ? name || "Active application" : "Research preview"}</strong>
          <span className="font-semibold text-blue-700 dark:text-sky-300">Experiment 04{schema && <> · {Object.keys(answers).length} of {shown.length} visible questions answered</>}</span>
        </div>
        <p className="mt-2 text-slate-600 dark:text-slate-300">{recording
          ? "Only a complete assessment recorded with verified officer access can complete Step 2."
          : "Use synthetic answers to test the trained model. No database or Step 1 is required. Preview results are not saved."}</p>
        {(id || recordFor) && <label className="mt-3 flex items-center gap-2">
          <input type="checkbox" checked={Boolean(recordFor)} disabled={busy}
            onChange={event=>{
              setRecordFor(event.target.checked ? id : undefined);
              setAnswers({}); setResult(undefined); setError("");
            }}/>
          Record against the active case instead (verified officer required). Switching clears answers.
        </label>}
        {recorded && <div className="mt-3 flex flex-wrap justify-between gap-3 font-semibold text-teal-700 dark:text-teal-300">
          Recorded profile · {saved || previous?.profileName}
          <Link to="/financial-wellbeing?flow=assessment">Continue to Step 3 →</Link></div>}
      </div>
      {loading && <p role="status">{retrying ? "Waiting for the assessment service. Retrying automatically…" : "Loading questionnaire…"}</p>}
      {!loading && !schema && <button onClick={()=>retry(attempt+1)}>Retry questionnaire</button>}
      {schema && <form onSubmit={submit} className="space-y-4">
        <p className="text-sm">Leave unanswered items blank for a partial assessment. Never request a PIN or password.</p>
        {dimensions.map((dimension,i) => {
          const Icon = icons[i];
          const questions = shown.filter(([,f]) => f.dimension === dimension);
          return <fieldset key={dimension} disabled={busy} className="min-w-0 rounded-3xl border border-sky-100 bg-white p-5 shadow-sm sm:p-6 dark:border-sky-900 dark:bg-navy-900">
            <legend className="sr-only">{dimension}</legend>
            <h2 className="mb-4 flex items-center gap-3 text-lg font-bold"><span className="rounded-xl bg-blue-50 p-2 text-blue-700"><Icon size={20}/></span>{dimension}</h2>
            <div className="grid gap-5 md:grid-cols-2">
              {questions.map(([key,f]) => <label key={key} className="flex min-w-0 flex-col justify-between gap-2 text-sm font-semibold">
                {f.question}
                <select name={key} value={answers[key] ?? ""} onChange={e=>change(key,e.target.value)}
                  className="w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-3 text-sm font-normal focus:ring-2 focus:ring-blue-500 dark:border-slate-600 dark:bg-navy-950">
                  <option value="">Select an answer</option>
                  {Object.entries(f.options).map(([code,[label]]) => <option key={code} value={code}>{label}</option>)}
                </select>
              </label>)}
            </div>
            {!questions.length && <p className="text-sm">Phone safety questions apply only to personal phone owners.</p>}
            {i===1 && conflict && <p role="alert" className="mt-3 text-amber-700">Confirm the account and debit card answers before continuing.</p>}
          </fieldset>;
        })}
        <button disabled={busy || conflict || (!!recordFor && !recording) || !Object.keys(answers).length}
          className="inline-flex items-center gap-3 rounded-xl bg-blue-700 px-5 py-3 text-sm font-bold text-white hover:bg-blue-800 disabled:opacity-50">
          {busy ? "Assessing…" : recording ? "Assess and record Step 2" : "Preview assessment"}<ArrowRight size={16}/>
        </button>
      </form>}
      {error && <p role="alert" className="rounded-xl bg-amber-50 p-4 text-sm font-medium text-amber-900">{error}</p>}
      {result && <div tabIndex={-1} ref={results} className="scroll-mt-24 outline-none"><Results result={result}/></div>}
  </div>;
}

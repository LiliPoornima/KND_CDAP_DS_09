import { FormEvent, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { AlertTriangle, ArrowLeft, ArrowRight, CheckCircle2, CircleHelp, LoaderCircle, LockKeyhole } from "lucide-react";
import { apiPost } from "../api/client";
import AssessmentProgressBar from "../components/AssessmentProgressBar";
import PageHeader from "../components/PageHeader";
import { useLoanCase } from "../context/LoanCaseContext";
import { ADDITIONAL_CODED_QUESTIONS, MODEL_INPUTS, RESPONSE_STATES, SOURCE_QUESTIONS } from "./assessmentSchema";

const DIMENSIONS = [
  "Digital Connectivity",
  "Financial Access",
  "Digital Financial Usage",
  "Digital Safety",
  "Financial Resilience",
] as const;
interface Component02Response {
  status: "NOT_READY";
  application_reference: string;
  message: string;
  source_blockers: Array<{ variable: string; source: string; reason: string }>;
  scores: null;
  profile: null;
  gaps: null;
  shap: null;
  recommendations: [];
}

function Card({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return <section className={`rounded-3xl border border-sky-100 bg-white p-5 shadow-sm sm:p-6 dark:border-sky-400/20 dark:bg-navy-900 ${className}`}>{children}</section>;
}

export function CustomerAssessmentPage() {
  const { caseId = "current" } = useParams();
  const { loanCase, casesList } = useLoanCase();
  const selectedCase = casesList.find(item => item.applicant_reference === caseId)
    || casesList.find(item => item.applicant_reference === loanCase.applicantReference);
  const questions = [...SOURCE_QUESTIONS, ...ADDITIONAL_CODED_QUESTIONS];
  const allQuestions = questions;
  const [answers, setAnswers] = useState<Record<string, string>>(() => Object.fromEntries(
    questions.map(question => [question.key, question.showWhen ? "NOT_ASKED" : "MISSING"]),
  ));
  const [attempted, setAttempted] = useState(false);
  const [validationError, setValidationError] = useState("");
  const [running, setRunning] = useState(false);
  const [blockMessage, setBlockMessage] = useState("");
  const [sourceBlockers, setSourceBlockers] = useState<Component02Response["source_blockers"]>([]);
  const applicantName = selectedCase?.applicant_name;
  const visibleQuestions = questions.filter(question => !question.showWhen || question.showWhen(answers));
  const questionCount = SOURCE_QUESTIONS.length + ADDITIONAL_CODED_QUESTIONS.length;

  function updateAnswer(key: string, value: string) {
    setAnswers(current => {
      const next = { ...current, [key]: value };
      for (const question of questions) {
        if (!question.showWhen) continue;
        if (!question.showWhen(next)) {
          next[question.key] = "NOT_ASKED";
        } else if (next[question.key] === "NOT_ASKED") {
          next[question.key] = "MISSING";
        }
      }
      return next;
    });
    setAttempted(false);
    setValidationError("");
  }

  async function runAssessment(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const invalid = allQuestions.find(question => {
      const value = answers[question.key] || "MISSING";
      return !["MISSING", "NOT_ASKED", "NOT_APPLICABLE", ...question.options.map(option => String(option.code))].includes(value);
    });
    if (invalid) {
      setValidationError(`Check the selected response for ${invalid.key}. It does not match the approved response codes.`);
      setAttempted(false);
      return;
    }
    setValidationError("");
    setRunning(true);
    setAttempted(false);
    setBlockMessage("");
    try {
      const responses = Object.fromEntries(allQuestions.map(question => {
        const selected = answers[question.key] || "MISSING";
        const code = question.options.find(option => String(option.code) === selected)?.code;
        return [question.key, code === undefined ? { state: selected } : { state: "ANSWERED", code }];
      }));
      const result = await apiPost<Component02Response>("/api/component02/v1/assess", {
        application_reference: caseId,
        form_schema_version: "2O-Y-v2.0",
        responses,
      });
      setAttempted(true);
      setBlockMessage(result.message);
      setSourceBlockers(result.source_blockers);
    } catch (error) {
      setValidationError(error instanceof Error ? error.message : "The Component 02 assessment service is unavailable.");
    } finally {
      setRunning(false);
    }
  }

  return <div className="mx-auto max-w-7xl space-y-5 px-4 py-5 sm:px-6 lg:px-8 lg:py-7">
    <AssessmentProgressBar currentStep={2} step2CompletedOverride={false} />
    <PageHeader eyebrow="Component 02 · Step 2" title="Customer Financial Inclusion Assessment" subtitle="A research assessment form based on the 2O-Y-v2.0 source-question schema. Customer scoring is currently blocked until the complete 19-variable input contract is field-ready." />

    <Card>
      <div className="grid gap-4 sm:grid-cols-3">
        <div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Selected application</div><div className="mt-1 text-sm font-extrabold text-slate-900 dark:text-white">{caseId}</div></div>
        <div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Applicant</div><div className="mt-1 text-sm font-bold text-slate-900 dark:text-white">{applicantName || "Name not available in case context"}</div></div>
        <div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Form coverage</div><div className="mt-1 text-sm font-bold text-slate-900 dark:text-white">{questionCount} displayed questions · {MODEL_INPUTS.length} model variables tracked</div></div>
      </div>
      <div className="mt-4 flex flex-wrap gap-3">
        <Link to="/applicant-assessment?flow=assessment" className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-4 py-2 text-sm font-bold text-blue-800 dark:bg-navy-950 dark:text-sky-200"><ArrowLeft size={15} />Back to Step 1</Link>
        <Link to="/financial-wellbeing?flow=assessment" className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-sky-500 to-blue-600 px-4 py-2 text-sm font-bold text-white">Continue to Step 3<ArrowRight size={15} /></Link>
      </div>
    </Card>

    <div role="status" className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm leading-relaxed text-amber-950 dark:bg-amber-500/10 dark:text-amber-100">
      <div className="flex items-start gap-2"><AlertTriangle size={18} className="mt-0.5 shrink-0" /><div><b>Research form available; customer scoring is blocked.</b><p className="mt-1">The authoritative 2O-Y-v2.0 schema is marked NOT_FIELD_READY_TWO_SOURCE_MACRO_BLOCKERS. The form keeps source answers in memory only. It does not call the older eight-input scorer.</p></div></div>
    </div>

    <form onSubmit={runAssessment} className="space-y-5" noValidate>
      {DIMENSIONS.map(dimension => {
        const fields = visibleQuestions.filter(question => question.dimension === dimension);
        const conditionalPending = questions.filter(question => question.dimension === dimension && question.showWhen && !question.showWhen(answers));
        if (!fields.length && !conditionalPending.length) return null;
        return <Card key={dimension}>
          <div className="flex flex-wrap items-start justify-between gap-3"><div><h2 className="text-base font-extrabold text-slate-900 dark:text-white">{dimension}</h2><p className="mt-1 text-xs text-slate-500">Questions are optional in the approved source schema. Keep missing, not asked and not applicable separate.</p></div><span className="rounded-full bg-sky-50 px-3 py-1 text-[10px] font-bold text-blue-800 dark:bg-sky-300/10 dark:text-sky-200">{fields.length} shown</span></div>
          <div className="mt-4 grid gap-4 lg:grid-cols-2">
            {fields.map(question => <label key={question.key} htmlFor={`c02-${question.key}`} className="block rounded-2xl border border-sky-100 bg-slate-50/70 p-4 text-sm font-semibold text-slate-800 dark:border-sky-300/10 dark:bg-navy-950 dark:text-slate-100">
              <span className="block"><span className="mr-2 rounded bg-white px-1.5 py-0.5 font-mono text-[10px] text-slate-500 dark:bg-navy-900">{question.key}</span>{question.label}<span className="ml-2 text-[10px] font-medium text-slate-500">Optional</span></span>
              <select id={`c02-${question.key}`} value={answers[question.key] || "MISSING"} onChange={event => updateAnswer(question.key, event.target.value)} className="mt-3 w-full rounded-xl border border-sky-200 bg-white px-3 py-2.5 text-sm font-normal dark:bg-navy-900">
                {RESPONSE_STATES.map(state => <option key={state.value} value={state.value}>{state.label}</option>)}
                {question.options.map(option => <option key={option.code} value={String(option.code)}>{option.code} · {option.label}</option>)}
              </select>
              {(question.routingNote || question.helpText) && <span className="mt-2 block text-[11px] font-normal leading-relaxed text-slate-500">{question.routingNote}{question.routingNote && question.helpText ? " " : ""}{question.helpText}</span>}
            </label>)}
            {conditionalPending.map(question => <div key={question.key} className="rounded-2xl border border-dashed border-slate-200 bg-slate-50 p-4 text-xs text-slate-500 dark:border-slate-700 dark:bg-navy-950"><b className="font-mono">{question.key}</b> · {question.label}<div className="mt-2">Not asked by the current questionnaire route. {question.routingNote}</div></div>)}
          </div>
        </Card>;
      })}

      <Card>
        <div className="flex items-start gap-3"><CircleHelp size={19} className="mt-0.5 text-blue-700 dark:text-sky-300" /><div><h2 className="font-extrabold text-slate-900 dark:text-white">19-variable model input register</h2><p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">All 19 intended model inputs are listed below. Several require constructed values or source questions not collected by this schema, so the form cannot safely produce Scenario A scores yet.</p></div></div>
        <div className="mt-4 overflow-x-auto"><table className="w-full min-w-[700px] text-left text-xs"><thead><tr className="border-b border-sky-100 text-[10px] uppercase tracking-wide text-slate-500"><th className="p-2">Variable</th><th className="p-2">Research dimension</th><th className="p-2">Input readiness</th></tr></thead><tbody>{MODEL_INPUTS.map(item => <tr key={item.key} className="border-b border-slate-100 align-top dark:border-sky-300/10"><td className="p-2 font-mono font-bold">{item.key}</td><td className="p-2">{item.dimension}</td><td className={`p-2 ${item.status.startsWith("BLOCKED") ? "font-bold text-rose-700 dark:text-rose-300" : "text-slate-600 dark:text-slate-300"}`}>{item.status}</td></tr>)}</tbody></table></div>
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-sky-100 pt-4 dark:border-sky-300/10"><div className="text-xs text-slate-500">All source fields are optional. Client and API validation check supplied codes and conditional routing; scoring remains blocked.</div><button type="submit" disabled={running} className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-sky-500 to-blue-600 px-5 py-3 text-sm font-extrabold text-white disabled:opacity-60">{running ? <LoaderCircle size={17} className="animate-spin" /> : <CheckCircle2 size={17} />}{running ? "Validating assessment…" : "Run Financial Inclusion Assessment"}</button></div>
      </Card>
    </form>

    {validationError && <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-sm text-rose-900">{validationError}</div>}
    {attempted && <div role="alert" className="rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm leading-relaxed text-rose-950"><b>Assessment not run.</b><p className="mt-1">{blockMessage}</p><ul className="mt-3 list-disc space-y-1 pl-5">{sourceBlockers.map(item => <li key={`${item.variable}-${item.source}`}><b>{item.variable}:</b> {item.reason} <span className="font-mono">({item.source})</span></li>)}</ul></div>}

    <section aria-labelledby="c02-overview" className="space-y-4">
      <div><div className="text-[10px] font-bold uppercase tracking-widest text-sky-600">Research insights · same page</div><h2 id="c02-overview" className="mt-1 text-xl font-extrabold text-slate-900 dark:text-white">Financial Inclusion Overview</h2></div>
      <Card><div className="grid gap-4 sm:grid-cols-3"><div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Application reference</div><div className="mt-1 font-extrabold">{caseId}</div></div><div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Assessment status</div><div className="mt-1 font-extrabold">Not computed · contract blocked</div></div><div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Customer profile</div><div className="mt-1 font-extrabold">Not assigned</div></div></div><p className="mt-4 rounded-xl border border-amber-100 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">Five scores and the score chart are unavailable because no approved 19-input customer scoring endpoint exists. Research artifacts are not customer results.</p></Card>
    </section>

    <section aria-labelledby="c02-dimensions" className="space-y-4"><h2 id="c02-dimensions" className="text-xl font-extrabold text-slate-900 dark:text-white">Five-Dimension Insights</h2><div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">{DIMENSIONS.map(dimension => <Card key={dimension}><div className="text-xs font-bold text-slate-700 dark:text-slate-200">{dimension}</div><div className="mt-3 text-sm font-semibold text-slate-400">Unavailable</div><div className="mt-1 text-[11px] text-slate-500">No customer score calculated</div></Card>)}</div></section>

    <section aria-labelledby="c02-profile" className="space-y-4"><h2 id="c02-profile" className="text-xl font-extrabold text-slate-900 dark:text-white">Customer Inclusion Profile</h2><Card><p className="text-sm font-semibold">Profile ID and name unavailable.</p><p className="mt-1 text-xs text-slate-500">The saved Stage 2O-S k=5 model cannot assign this customer's profile without approved customer dimension scores.</p></Card></section>

    <section aria-labelledby="c02-gaps" className="space-y-4"><h2 id="c02-gaps" className="text-xl font-extrabold text-slate-900 dark:text-white">Inclusion Gaps</h2><Card><p className="text-sm font-semibold">Customer gaps unavailable.</p><p className="mt-1 text-xs text-slate-500">No positive dimension gaps can be calculated without customer scores and the approved research-cohort reference means. Any future gaps are descriptive comparisons, not official thresholds or causal findings.</p></Card></section>

    <section aria-labelledby="c02-shap" className="space-y-4"><h2 id="c02-shap" className="text-xl font-extrabold text-slate-900 dark:text-white">SHAP Explanations</h2><Card><p className="text-sm font-semibold">Customer-selected profile SHAP explanation unavailable.</p><p className="mt-1 text-xs text-slate-500">Stage 2O-U explains the supervised approximation of Stage 2O-S K-Means labels. It is not causal or an intervention-effect estimate. The independent fin11c research model is not used here.</p></Card></section>

    <section aria-labelledby="c02-recommendations" className="space-y-4"><h2 id="c02-recommendations" className="text-xl font-extrabold text-slate-900 dark:text-white">Recommendations</h2><Card><div className="flex items-start gap-2"><LockKeyhole size={17} className="mt-0.5 text-slate-500" /><div><p className="text-sm font-semibold">No recommendations generated.</p><p className="mt-1 text-xs text-slate-500">The Stage 2O-V rules require validated customer gaps and input counts. No recommendation text is inferred while those inputs are blocked. Recommendations, when available, support officer review and do not approve or reject loans.</p></div></div></Card></section>

    <div className="flex flex-wrap justify-between gap-3 pb-2"><Link to="/applicant-assessment?flow=assessment" className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-4 py-2 text-sm font-bold text-blue-800 dark:bg-navy-950 dark:text-sky-200"><ArrowLeft size={15} />Back to Step 1</Link><Link to="/financial-wellbeing?flow=assessment" className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-sky-500 to-blue-600 px-4 py-2 text-sm font-bold text-white">Continue to Step 3<ArrowRight size={15} /></Link></div>
  </div>;
}

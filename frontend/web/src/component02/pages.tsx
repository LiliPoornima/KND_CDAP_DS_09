import { FormEvent, useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { apiGet, apiPost } from "../api/client";
import PageHeader from "../components/PageHeader";
import { useLoanCase } from "../context/LoanCaseContext";
import { Component02AssessmentResult, InclusionDimensionEvidence, useComponent02Workspace } from "./WorkspaceContext";
import { AlertCircle, ArrowRight, BadgeCheck, Info, LoaderCircle, UsersRound } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

interface SchemaOption { value: number | null; label: string }
interface SchemaField { key: string; label: string; dimension: string; options: SchemaOption[] }
interface AssessmentSchema { fields: SchemaField[] }
interface ResearchOverview {
  row_count: number;
  economy_count: number;
  cluster_distribution: Array<{ cluster_id: number; name: string; label: string; count: number; share: number }>;
  cluster_names: Record<string, string>;
  profile_descriptions: Record<string, string>;
}

const DIMENSIONS = [
  { key: "score_connectivity", label: "Digital Connectivity", short: "Connectivity" },
  { key: "score_financial_access", label: "Financial Access", short: "Financial Access" },
  { key: "score_digital_financial_usage", label: "Digital Financial Usage", short: "Digital Financial Usage" },
  { key: "score_digital_safety", label: "Digital Safety", short: "Digital Safety" },
  { key: "score_financial_resilience", label: "Financial Resilience", short: "Financial Resilience" },
];
const SHAP_FEATURE_LABELS: Record<string, string> = {
  female: "Sex", educ: "Education", inc_q: "Income group", emp_in: "Employment",
  urbanicity: "Urbanicity", regionwb: "World Bank region", age: "Age",
};
type ExtraResponse = { state: "ANSWERED"; code: number } | { state: "MISSING" | "NOT_ASKED" | "NOT_APPLICABLE" };
const WAGE_OPTIONS: Array<[number, string]> = [
  [1, "Received a wage payment into an account"],
  [2, "Received a wage payment in cash only"],
  [3, "Received a wage payment via another method"],
  [4, "Did not receive a wage payment"],
  [5, "Don't know / refused"],
];
const TRANSFER_OPTIONS: Array<[number, string]> = [
  [1, "Received government transfers into an account"],
  [2, "Received government transfers in cash only"],
  [3, "Received government transfers via another method"],
  [4, "Did not receive government transfers"],
  [5, "Don't know / refused"],
];

function Shell({ eyebrow, title, subtitle, children }: { eyebrow: string; title: string; subtitle: string; children: React.ReactNode }) {
  return <><PageHeader eyebrow={eyebrow} title={title} subtitle={subtitle} />{children}</>;
}
function Card({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return <section className={`rounded-3xl border border-sky-100 bg-white p-5 shadow-sm sm:p-6 dark:border-sky-400/20 dark:bg-navy-900 ${className}`}>{children}</section>;
}
function EmptyResult({ title = "No customer result yet", note }: { title?: string; note: string }) {
  return <Card><div className="mx-auto max-w-xl py-7 text-center"><div className="mx-auto grid h-12 w-12 place-items-center rounded-2xl bg-sky-50 text-blue-700 dark:bg-sky-400/10 dark:text-sky-300"><Info size={21} /></div><h2 className="mt-4 text-lg font-bold text-slate-900 dark:text-white">{title}</h2><p className="mx-auto mt-2 max-w-lg text-sm leading-relaxed text-slate-600 dark:text-slate-300">{note}</p><Link to="../assessment" className="mt-4 inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-sky-500 to-blue-600 px-4 py-2.5 text-sm font-bold text-white">Enter assessment inputs <ArrowRight size={16} /></Link></div></Card>;
}
function IncompleteResult({ result }: { result: Component02AssessmentResult["result"] }) {
  return <div role="status" className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-950 dark:bg-amber-500/10 dark:text-amber-100"><div className="flex items-start gap-2"><AlertCircle size={18} className="mt-0.5 shrink-0" /><div><b>Inputs are incomplete. No profile has been assigned.</b><p className="mt-1 text-xs">{result.message || "One or more dimensions could not be calculated from the available responses."}</p>{result.unavailable_dimensions?.length ? <p className="mt-2 text-xs"><b>Unavailable dimensions:</b> {result.unavailable_dimensions.join(", ")}</p> : null}<p className="mt-2 text-[11px]">Missing responses were not changed to No or imputed.</p></div></div></div>;
}
function ScoreBadge({ value }: { value: number | null | undefined }) {
  return typeof value === "number" && Number.isFinite(value)
    ? <span className="text-2xl font-extrabold text-blue-800 dark:text-sky-300">{(value * 100).toFixed(1)}%</span>
    : <span className="text-sm font-semibold text-slate-400">Unavailable</span>;
}
function ResearchOverviewCard({ data }: { data: ResearchOverview | null }) {
  if (!data) return null;
  return <Card><div className="flex items-start gap-3"><UsersRound size={19} className="mt-0.5 text-blue-700 dark:text-sky-300" /><div className="min-w-0 flex-1"><h2 className="font-extrabold text-slate-900 dark:text-white">Research cohort reference</h2><p className="mt-1 text-xs text-slate-500">Research-wide descriptors only. These are not selected-application results.</p><div className="mt-3 flex flex-wrap gap-3 text-xs"><span><b>{data.row_count.toLocaleString()}</b> respondents</span><span><b>{data.economy_count.toLocaleString()}</b> economies</span></div><div className="mt-3 flex flex-wrap gap-2">{data.cluster_distribution.map(row => <span key={row.cluster_id} className="rounded-full border border-sky-100 px-2.5 py-1 text-[10px] text-slate-600 dark:border-sky-300/15 dark:text-slate-300">{row.name}: {row.share}% of research sample</span>)}</div></div></div></Card>;
}

export function CustomerAssessmentPage() {
  const { caseId = "current" } = useParams();
  const navigate = useNavigate();
  const { loanCase, casesList } = useLoanCase();
  const { setAssessment } = useComponent02Workspace();
  const [schema, setSchema] = useState<AssessmentSchema | null>(null);
  const [values, setValues] = useState<Record<string, number | null>>({});
  const [wages, setWages] = useState<ExtraResponse>({ state: "MISSING" });
  const [transfers, setTransfers] = useState<ExtraResponse>({ state: "MISSING" });
  const [loadingSchema, setLoadingSchema] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [incomplete, setIncomplete] = useState<Component02AssessmentResult["result"] | null>(null);
  const selectedCase = casesList.find(item => item.applicant_reference === caseId) || casesList.find(item => item.applicant_reference === loanCase.applicantReference);

  useEffect(() => {
    let active = true;
    apiGet<AssessmentSchema>("/api/financial-inclusion/individual/schema")
      .then(data => { if (active) { setSchema(data); setValues(Object.fromEntries(data.fields.map(field => [field.key, null]))); } })
      .catch(err => { if (active) setError(String(err.message || err)); })
      .finally(() => { if (active) setLoadingSchema(false); });
    return () => { active = false; };
  }, []);

  const groups = useMemo(() => (schema?.fields || []).reduce<Record<string, SchemaField[]>>((acc, field) => {
    (acc[field.dimension] ||= []).push(field);
    return acc;
  }, {}), [schema]);
  function setAnswer(key: string, raw: string) {
    setValues(current => ({ ...current, [key]: raw === "" ? null : Number(raw) }));
    setIncomplete(null); setAssessment(null); setError("");
  }
  async function calculate(event: FormEvent) {
    event.preventDefault();
    if (caseId !== loanCase.applicantReference) {
      setError("The selected application context changed. Reopen Step 2 from the current loan application so results stay attached to the selected case.");
      return;
    }
    setSubmitting(true); setError(""); setIncomplete(null);
    try {
      const response = await apiPost<Component02AssessmentResult>("/api/financial-inclusion/individual/assess", values);
      setAssessment(response);
      if (response.result.status === "success" && response.result.profile) navigate(`../overview`);
      else setIncomplete(response.result);
    } catch (err) { setError(String(err instanceof Error ? err.message : err)); }
    finally { setSubmitting(false); }
  }
  const answered = Object.values(values).filter(value => value !== null).length;
  const applicantName = selectedCase?.applicant_name;

  return <Shell eyebrow="Step 2 · Financial Inclusion" title="Customer Assessment" subtitle="Enter the existing Scenario A indicators to calculate the available five-dimension profile. Responses stay in this page's memory and are not persisted.">
    <Card><div className="grid gap-4 sm:grid-cols-3"><div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Selected application</div><div className="mt-1 text-sm font-extrabold text-slate-900 dark:text-white">{caseId}</div></div><div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Applicant</div><div className="mt-1 text-sm font-bold text-slate-900 dark:text-white">{applicantName || "Name not available in case context"}</div></div><div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Scoring input coverage</div><div className="mt-1 text-sm font-bold text-slate-900 dark:text-white">{answered} of {schema?.fields.length || 8} existing inputs</div></div></div></Card>
    {error && <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-sm text-rose-900">{error}</div>}
    {incomplete && <IncompleteResult result={incomplete} />}
    {loadingSchema ? <Card><div className="flex items-center gap-2 text-sm text-slate-500"><LoaderCircle size={17} className="animate-spin" />Loading the existing assessment schema…</div></Card> : schema && <form onSubmit={calculate} className="space-y-5">
      {Object.entries(groups).map(([dimension, fields]) => <Card key={dimension}><h2 className="text-base font-extrabold text-slate-900 dark:text-white">{dimension}</h2><div className="mt-3 grid gap-4 md:grid-cols-2">{fields.map(field => <label key={field.key} className="block text-sm font-semibold text-slate-800 dark:text-slate-100">{field.label}<select value={values[field.key] === null || values[field.key] === undefined ? "" : String(values[field.key])} onChange={event => setAnswer(field.key, event.target.value)} className="mt-2 w-full rounded-xl border border-sky-200 bg-white px-3 py-2.5 text-sm font-normal dark:bg-navy-950"><option value="">Not available / not collected</option>{field.options.filter(option => option.value !== null).map(option => <option key={String(option.value)} value={String(option.value)}>{option.label}</option>)}</select><span className="mt-1 block text-[10px] font-normal text-slate-500">Use Not available when not asked or unknown; it stays missing.</span></label>)}</div></Card>)}
      <Card><div className="flex items-start gap-2"><Info size={17} className="mt-0.5 text-blue-700 dark:text-sky-300" /><div><h2 className="font-extrabold text-slate-900 dark:text-white">Additional wage and transfer responses</h2><p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">These supplied response labels are collected only in page memory. They are not part of the existing eight-input scoring endpoint and do not affect the result. Their upstream indicator construction formulas have not been independently verified.</p></div></div><div className="mt-4 grid gap-4 md:grid-cols-2">{[
        { key: "receive_wages", label: "How were wage payments received?", value: wages, setter: setWages, options: WAGE_OPTIONS },
        { key: "receive_transfers", label: "How were government transfers received?", value: transfers, setter: setTransfers, options: TRANSFER_OPTIONS },
      ].map(field => <label key={field.key} className="block text-sm font-semibold text-slate-800 dark:text-slate-100">{field.label}<select value={field.value.state === "ANSWERED" ? String(field.value.code) : field.value.state} onChange={event => { const next = event.target.value; if (next === "MISSING" || next === "NOT_ASKED" || next === "NOT_APPLICABLE") field.setter({ state: next }); else field.setter({ state: "ANSWERED", code: Number(next) }); }} className="mt-2 w-full rounded-xl border border-sky-200 bg-white px-3 py-2.5 text-sm font-normal dark:bg-navy-950"><option value="MISSING">Missing / not collected</option><option value="NOT_ASKED">Not asked</option><option value="NOT_APPLICABLE">Not applicable</option>{field.options.map(([code, labelText]) => <option key={code} value={String(code)}>{code} · {labelText}</option>)}</select><span className="mt-1 block text-[10px] font-normal text-slate-500">Codes 1–5 are preserved as supplied; missing, not asked and not applicable remain separate states.</span></label>)}</div></Card>
      <Card><div className="flex flex-wrap items-center justify-between gap-3"><div><h2 className="font-extrabold text-slate-900 dark:text-white">Calculate available profile</h2><p className="mt-1 text-xs text-slate-500">The existing backend blocks profile assignment unless all five dimension scores are available. No data is written to localStorage or PostgreSQL.</p></div><button type="submit" disabled={submitting} className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-sky-500 to-blue-600 px-4 py-2.5 text-sm font-bold text-white disabled:opacity-50">{submitting ? <LoaderCircle size={16} className="animate-spin" /> : <BadgeCheck size={16} />}{submitting ? "Calculating…" : "Calculate Financial Inclusion Profile"}</button></div></Card>
    </form>}
    <div className="flex flex-wrap justify-between gap-3"><Link to="/applicant-assessment?flow=assessment" className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-4 py-2 text-sm font-bold text-blue-800 dark:bg-navy-950 dark:text-sky-200">Back to Step 1</Link><Link to="/financial-wellbeing?flow=assessment" className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-4 py-2 text-sm font-bold text-blue-800 dark:bg-navy-950 dark:text-sky-200">Continue to Step 3 <ArrowRight size={15} /></Link></div>
  </Shell>;
}

export function FinancialInclusionOverviewPage() {
  const { caseId = "current" } = useParams();
  const { assessment } = useComponent02Workspace();
  const [cohort, setCohort] = useState<ResearchOverview | null>(null);
  useEffect(() => { let active = true; apiGet<ResearchOverview>("/api/financial-inclusion/overview").then(data => { if (active) setCohort(data); }).catch(() => {}).finally(() => {}); return () => { active = false; }; }, []);
  const result = assessment?.result;
  const hasProfile = result?.status === "success" && result.profile;
  return <Shell eyebrow="Step 2 · Selected application" title="Financial Inclusion Overview" subtitle="Customer-specific results appear only after the existing scorer returns a complete result. Research-wide counts are labelled separately.">
    <Card><div className="grid gap-4 sm:grid-cols-3"><div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Application reference</div><div className="mt-1 text-sm font-extrabold">{caseId}</div></div><div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Assessment status</div><div className="mt-1 text-sm font-extrabold">{hasProfile ? "Computed · current page session" : result ? "Incomplete inputs" : "Not calculated"}</div></div><div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">K-Means profile</div><div className="mt-1 text-sm font-extrabold">{hasProfile ? result.profile?.profile_name : "Unavailable"}</div></div></div></Card>
    {hasProfile ? <Card><div className="flex flex-wrap items-center justify-between gap-3"><div><div className="text-xs font-bold uppercase tracking-wide text-blue-700 dark:text-sky-300">Actual computed customer results</div><h2 className="mt-1 text-xl font-extrabold text-slate-900 dark:text-white">{result.profile?.profile_name}</h2><p className="mt-1 max-w-3xl text-sm text-slate-600 dark:text-slate-300">{result.profile?.profile_description}</p></div><span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-bold text-emerald-800 dark:bg-emerald-400/10 dark:text-emerald-200">K-Means k=5 · cluster {result.profile?.cluster_id}</span></div><div className="mt-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-5">{DIMENSIONS.map(dim => <div key={dim.key} className="rounded-2xl border border-sky-100 bg-sky-50/50 p-4 dark:border-sky-300/10 dark:bg-sky-300/5"><div className="text-xs font-bold text-slate-600 dark:text-slate-300">{dim.label}</div><div className="mt-2"><ScoreBadge value={result.dimension_scores[dim.key]} /></div><div className="mt-3 h-1.5 rounded-full bg-slate-100 dark:bg-slate-700"><div className="h-1.5 rounded-full bg-gradient-to-r from-sky-400 to-blue-600" style={{ width: `${Math.max(0, Math.min(100, (result.dimension_scores[dim.key] || 0) * 100))}%` }} /></div></div>)}</div></Card> : <EmptyResult note={result?.message || "Enter the existing eight assessment indicators to calculate the available five-dimension result. Missing inputs are not imputed."} />}
    <ResearchOverviewCard data={cohort} />
    <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs leading-relaxed text-amber-900 dark:bg-amber-400/10 dark:text-amber-100">This prototype uses the existing eight-input Scenario A endpoint. It is not the final 19-variable assessment contract. Wage and transfer response labels are collected separately and are not used to calculate these results.</div>
  </Shell>;
}

export function FiveDimensionInsightsPage() {
  const { assessment } = useComponent02Workspace();
  const result = assessment?.result;
  const scores = result?.dimension_scores || {};
  const chartData = DIMENSIONS.map(item => ({ dimension: item.short, score: typeof scores[item.key] === "number" ? Number((scores[item.key]! * 100).toFixed(1)) : null }));
  return <Shell eyebrow="Actual result coverage" title="Five-Dimension Insights" subtitle="Scores use the existing Scenario A dimension maps and are displayed only when returned by the research scorer.">
    {result?.status === "success" ? <Card><div className="h-72 w-full"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartData} margin={{ top: 12, right: 16, left: 4, bottom: 34 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="dimension" angle={-20} textAnchor="end" interval={0} height={54} tick={{ fontSize: 11 }} /><YAxis domain={[0,100]} tickFormatter={value => `${value}%`} /><Tooltip formatter={value => [`${value}%`, "Computed score"]} /><Bar dataKey="score" fill="#0284c7" radius={[7,7,0,0]} /></BarChart></ResponsiveContainer></div><p className="mt-3 text-xs text-slate-500">Dimension scores are descriptive indicators from the existing mappings, not financial access guarantees or creditworthiness measures.</p></Card> : <EmptyResult note={result?.message || "No valid customer dimension scores are available for this selected application yet."} />}
    <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-5">{DIMENSIONS.map(item => <Card key={item.key}><div className="text-xs font-bold uppercase text-blue-700 dark:text-sky-300">{item.label}</div><div className="mt-3"><ScoreBadge value={scores[item.key]} /></div><div className="mt-3 text-[11px] text-slate-500">{scores[item.key] === null || scores[item.key] === undefined ? "Unavailable from current inputs" : "Computed from current page inputs"}</div></Card>)}</div>
  </Shell>;
}

export function CustomerProfilePage() {
  const { assessment } = useComponent02Workspace();
  const [cohort, setCohort] = useState<ResearchOverview | null>(null);
  useEffect(() => { let active = true; apiGet<ResearchOverview>("/api/financial-inclusion/overview").then(data => { if (active) setCohort(data); }).catch(() => {}); return () => { active = false; }; }, []);
  const profile = assessment?.result.status === "success" ? assessment.result.profile : null;
  return <Shell eyebrow="Final K-Means k=5 profile" title="Customer Inclusion Profile" subtitle="Profile assignment is from the existing validated K-Means model and appears only after all five scores are available.">
    {profile ? <Card><div className="text-xs font-bold uppercase tracking-wide text-blue-700 dark:text-sky-300">Computed customer assignment · Cluster {profile.cluster_id}</div><h2 className="mt-2 text-2xl font-extrabold text-slate-900 dark:text-white">{profile.profile_name}</h2><p className="mt-3 max-w-3xl text-sm leading-relaxed text-slate-600 dark:text-slate-300">{profile.profile_description}</p><p className="mt-4 rounded-xl bg-sky-50 p-3 text-xs text-slate-600 dark:bg-sky-300/10 dark:text-slate-300">{assessment?.result.interpretation_limit || "Descriptive profile; not a creditworthiness, loan eligibility, or causal assessment."}</p></Card> : <EmptyResult title="Profile unavailable for incomplete inputs" note={assessment?.result.message || "A K-Means profile is assigned only when all five dimension scores are computable."} />}
    {cohort && <Card><h2 className="font-extrabold text-slate-900 dark:text-white">Research cohort profile distribution</h2><p className="mt-1 text-xs text-slate-500">These counts describe the saved research sample, not this application.</p><div className="mt-3 space-y-2">{cohort.cluster_distribution.map(item => <div key={item.cluster_id} className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-sky-50/50 px-3 py-2 text-xs dark:bg-sky-300/5"><span className="font-semibold">Cluster {item.cluster_id} · {item.name}</span><span>{item.count.toLocaleString()} respondents · {item.share}%</span></div>)}</div></Card>}
  </Shell>;
}

export function InclusionGapsPage() {
  const { assessment } = useComponent02Workspace();
  const result = assessment?.result;
  const evidence = result?.status === "success" ? result.explanation?.dimension_evidence || [] : [];
  const rows = [...evidence].map((item: InclusionDimensionEvidence) => ({ ...item, positive_gap: Math.max(0, item.cluster_mean_score - item.individual_score) })).sort((a,b) => b.positive_gap - a.positive_gap);
  return <Shell eyebrow="Research cohort comparison" title="Inclusion Gaps" subtitle="Below-profile-mean differences are shown only from actual model explanation evidence for a completed customer profile.">
    {rows.length ? <Card><div className="overflow-x-auto"><table className="w-full min-w-[680px] text-left text-sm"><thead><tr className="border-b border-sky-100 text-[10px] uppercase tracking-wide text-slate-500"><th className="p-3">Dimension</th><th className="p-3">Customer score</th><th className="p-3">Assigned profile mean</th><th className="p-3">Positive gap</th><th className="p-3">Rank</th></tr></thead><tbody>{rows.map((row,index) => <tr key={row.feature} className="border-b border-slate-100 dark:border-sky-300/10"><td className="p-3 font-semibold">{row.dimension}</td><td className="p-3">{row.individual_score.toFixed(3)}</td><td className="p-3">{row.cluster_mean_score.toFixed(3)}</td><td className="p-3">{row.positive_gap.toFixed(3)}</td><td className="p-3">{index+1}</td></tr>)}</tbody></table></div><p className="mt-3 text-xs leading-relaxed text-slate-500">Positive gap = max(0, assigned profile cohort mean − customer dimension score). Profile means are descriptive research references, not official World Bank thresholds or policy cutoffs.</p></Card> : <EmptyResult note="No profile-relative customer gaps are available until the existing scorer returns a complete five-dimension profile." />}
  </Shell>;
}

export function ShapExplanationsPage() {
  const { assessment } = useComponent02Workspace();
  const result = assessment?.result;
  const rows = result?.status === "success" ? [...assessment!.shap_global].filter(row => row.cluster_id === result.profile?.cluster_id).sort((a,b) => a.rank_within_cluster - b.rank_within_cluster) : [];
  return <Shell eyebrow="Supervised model research output" title="SHAP Explanations" subtitle="The existing artifact describes the supervised classifier that approximates K-Means labels.">
    {rows.length ? <Card><div className="rounded-xl border border-sky-100 bg-sky-50/50 p-3 text-xs leading-relaxed text-slate-700 dark:border-sky-300/15 dark:bg-sky-300/5 dark:text-slate-300">This is global, cluster-class SHAP feature importance from the saved research artifact, not a local explanation for this customer. SHAP is not causal and does not establish intervention effectiveness.</div><div className="mt-4 space-y-3">{rows.map(row => <div key={`${row.cluster_id}-${row.feature}`}><div className="flex justify-between gap-3 text-xs"><span className="font-semibold">{SHAP_FEATURE_LABELS[row.feature] || row.feature}</span><span>Rank {row.rank_within_cluster} · {row.mean_absolute_shap_decision_score.toFixed(4)}</span></div><div className="mt-1.5 h-2 rounded-full bg-slate-100 dark:bg-slate-700"><div className="h-2 rounded-full bg-sky-500" style={{ width: `${Math.min(100,row.mean_absolute_shap_decision_score / Math.max(...rows.map(item => item.mean_absolute_shap_decision_score),0.0001)*100)}%` }} /></div></div>)}</div></Card> : <EmptyResult title="SHAP context unavailable" note="A complete profile is needed to select the saved class-level SHAP rows. No SHAP values are created for incomplete inputs." />}
  </Shell>;
}

export function RecommendationsPage() {
  const { assessment } = useComponent02Workspace();
  const result = assessment?.result;
  const actions = result?.status === "success" ? result.explanation?.suggested_actions || [] : [];
  return <Shell eyebrow="Evidence-linked decision support" title="Recommendations" subtitle="Suggestions are returned by the existing rule-based profile explanation function. They are not loan product or eligibility recommendations.">
    {actions.length ? <div className="space-y-4">{actions.map((action,index) => <Card key={`${action.dimension}-${index}`}><div className="flex items-start justify-between gap-3"><div><div className="text-[10px] font-bold uppercase tracking-wide text-blue-700 dark:text-sky-300">{action.dimension}</div><h2 className="mt-1 font-extrabold text-slate-900 dark:text-white">{action.action}</h2></div><span className="rounded-full bg-sky-50 px-2.5 py-1 text-[10px] font-bold text-blue-800 dark:bg-sky-300/10 dark:text-sky-200">Research suggestion {index+1}</span></div><p className="mt-3 text-xs text-slate-600 dark:text-slate-300"><b>Reason:</b> {action.reason}</p>{action.stakeholder && <p className="mt-1 text-xs text-slate-500"><b>Relevant stakeholders:</b> {action.stakeholder}</p>}{action.monitor && <p className="mt-1 text-xs text-slate-500"><b>Possible follow-up measure:</b> {action.monitor}</p>}</Card>)}</div> : <EmptyResult title="Recommendations unavailable" note="Recommendations are shown only when the existing inference engine returns a complete customer profile and its evidence-linked actions." />}
    {actions.length > 0 && <p className="text-xs text-slate-500">The existing rule-based explainer prioritizes the customer's lowest-scoring dimensions. Suggestions are not guaranteed interventions and do not imply credit approval or rejection.</p>}
  </Shell>;
}

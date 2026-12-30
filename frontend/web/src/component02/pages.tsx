import { FormEvent, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, ArrowRight, CheckCircle2, CircleHelp, LoaderCircle } from "lucide-react";
import { apiPost } from "../api/client";
import AssessmentProgressBar from "../components/AssessmentProgressBar";
import PageHeader from "../components/PageHeader";
import { useLoanCase } from "../context/LoanCaseContext";
import {
  Component02AssessmentApiResponse,
  Component02ResponseValue,
  MODEL_INPUTS,
  RESPONSE_STATES,
  SOURCE_QUESTIONS,
} from "./assessmentSchema";

const DIMENSIONS = [
  "Digital Connectivity",
  "Financial Access",
  "Digital Financial Usage",
  "Digital Safety",
  "Financial Resilience",
] as const;

function initialAnswers(
  saved?: Record<string, Component02ResponseValue>,
): Record<string, string> {
  return Object.fromEntries(SOURCE_QUESTIONS.map(question => {
    const response = saved?.[question.key];
    return [
      question.key,
      response?.state === "ANSWERED" ? String(response.code) : response?.state || (question.showWhen ? "NOT_ASKED" : "MISSING"),
    ];
  }));
}

function Card({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return <section className={`rounded-3xl border border-sky-100 bg-white p-5 shadow-sm sm:p-6 dark:border-sky-400/20 dark:bg-navy-900 ${className}`}>{children}</section>;
}

function formatScore(score: number | null | undefined) {
  return score === null || score === undefined ? "Unavailable" : `${(score * 100).toFixed(1)}%`;
}

function humanDimension(feature: string) {
  return feature.replace(/__score$/, "").replace(/_/g, " ");
}

const DIMENSION_FEATURE_BY_NAME: Record<string, string> = {
  "Digital Connectivity": "connectivity__score",
  "Financial Access": "financial_access__score",
  "Digital Financial Usage": "digital_financial_usage__score",
  "Digital Safety": "digital_safety__score",
  "Financial Resilience": "financial_resilience__score",
};

export function CustomerAssessmentPage() {
  const { caseId = "current" } = useParams();
  const { loanCase, casesList, recordComponent02Assessment } = useLoanCase();
  const selectedCase = casesList.find(item => item.applicant_reference === caseId)
    || casesList.find(item => item.applicant_reference === loanCase.applicantReference);
  const savedAssessment = loanCase.applicantReference === caseId
    ? loanCase.component02Assessment
    : null;
  const [answers, setAnswers] = useState<Record<string, string>>(
    () => initialAnswers(savedAssessment?.sourceResponses),
  );
  const [running, setRunning] = useState(false);
  const [validationError, setValidationError] = useState("");
  const [persistenceError, setPersistenceError] = useState("");
  const visibleQuestions = SOURCE_QUESTIONS.filter(
    question => !question.showWhen || question.showWhen(answers),
  );
  const applicantName = selectedCase?.applicant_name;
  const result = savedAssessment?.result;

  useEffect(() => {
    setAnswers(initialAnswers(savedAssessment?.sourceResponses));
  }, [caseId, savedAssessment?.sourceResponses]);

  function updateAnswer(key: string, value: string) {
    setAnswers(current => {
      const next = { ...current, [key]: value };
      for (const question of SOURCE_QUESTIONS) {
        if (!question.showWhen) continue;
        if (!question.showWhen(next)) next[question.key] = "NOT_ASKED";
        else if (next[question.key] === "NOT_ASKED") next[question.key] = "MISSING";
      }
      return next;
    });
    setValidationError("");
    setPersistenceError("");
  }

  async function runAssessment(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const invalid = SOURCE_QUESTIONS.find(question => {
      const value = answers[question.key] || "MISSING";
      return ![
        "MISSING",
        "NOT_ASKED",
        "NOT_APPLICABLE",
        "DON'T_KNOW",
        "REFUSED",
        ...question.options.map(option => String(option.code)),
      ].includes(value);
    });
    if (invalid) {
      setValidationError(`Check the selected response for ${invalid.key}. It does not match the approved response codes.`);
      return;
    }

    setValidationError("");
    setPersistenceError("");
    setRunning(true);
    try {
      const sourceResponses = Object.fromEntries(SOURCE_QUESTIONS.map(question => {
        const selected = answers[question.key] || "MISSING";
        const code = question.options.find(option => String(option.code) === selected)?.code;
        const response: Component02ResponseValue = code === undefined
          ? { state: selected as Component02ResponseValue["state"] }
          : { state: "ANSWERED", code };
        return [question.key, response];
      }));
      const assessment = await apiPost<Component02AssessmentApiResponse>(
        "/api/component02/v1/assess",
        {
          application_reference: caseId,
          form_schema_version: "2O-Y-v2.0",
          responses: sourceResponses,
        },
      );
      try {
        await recordComponent02Assessment(sourceResponses, assessment, caseId);
      } catch (error) {
        setPersistenceError(
          error instanceof Error
            ? `Assessment calculated and retained in this browser, but server persistence failed: ${error.message}`
            : "Assessment calculated and retained in this browser, but server persistence failed.",
        );
      }
    } catch (error) {
      setValidationError(error instanceof Error ? error.message : "The Component 02 assessment service is unavailable.");
    } finally {
      setRunning(false);
    }
  }

  const canContinue = Boolean(result);
  const stepNavigation = canContinue
    ? <Link to="/financial-wellbeing?flow=assessment" className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-sky-500 to-blue-600 px-4 py-2 text-sm font-bold text-white">Continue to Step 3<ArrowRight size={15} /></Link>
    : <span aria-disabled="true" className="inline-flex cursor-not-allowed items-center gap-2 rounded-xl bg-slate-200 px-4 py-2 text-sm font-bold text-slate-500">Complete Step 2 assessment<ArrowRight size={15} /></span>;

  return <div className="mx-auto max-w-7xl space-y-5 px-4 py-5 sm:px-6 lg:px-8 lg:py-7">
    <AssessmentProgressBar currentStep={2} step2CompletedOverride={canContinue} />
    <PageHeader eyebrow="Component 02 · Step 2" title="Customer Financial Inclusion Assessment" subtitle="Capture the approved source responses, apply the original Scenario A scoring maps, and report unavailable dimensions without imputing answers." />

    <Card>
      <div className="grid gap-4 sm:grid-cols-3">
        <div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Selected application</div><div className="mt-1 text-sm font-extrabold text-slate-900 dark:text-white">{caseId}</div></div>
        <div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Applicant</div><div className="mt-1 text-sm font-bold text-slate-900 dark:text-white">{applicantName || "Name not available in case context"}</div></div>
        <div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Form coverage</div><div className="mt-1 text-sm font-bold text-slate-900 dark:text-white">{SOURCE_QUESTIONS.length} source questions · {MODEL_INPUTS.length} model variables tracked</div></div>
      </div>
      <div className="mt-4 flex flex-wrap gap-3">
        <Link to="/applicant-assessment?flow=assessment" className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-4 py-2 text-sm font-bold text-blue-800 dark:bg-navy-950 dark:text-sky-200"><ArrowLeft size={15} />Back to Step 1</Link>
        {stepNavigation}
      </div>
    </Card>

    <div role="status" className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm leading-relaxed text-amber-950 dark:bg-amber-500/10 dark:text-amber-100">
      <div className="flex items-start gap-2"><CircleHelp size={18} className="mt-0.5 shrink-0" /><div><b>Research limitations are applied per variable.</b><p className="mt-1">The original 19-variable and five-dimension Design A is retained. Unavailable constructed inputs remain missing; each dimension requires at least two valid mapped items. An overall K-Means profile is withheld unless all five scores are available.</p></div></div>
    </div>

    <form onSubmit={runAssessment} className="space-y-5" noValidate>
      {DIMENSIONS.map(dimension => {
        const fields = visibleQuestions.filter(question => question.dimension === dimension);
        const conditionalPending = SOURCE_QUESTIONS.filter(question => question.dimension === dimension && question.showWhen && !question.showWhen(answers));
        if (!fields.length && !conditionalPending.length) return null;
        return <Card key={dimension}>
          <div className="flex flex-wrap items-start justify-between gap-3"><div><h2 className="text-base font-extrabold text-slate-900 dark:text-white">{dimension}</h2><p className="mt-1 text-xs text-slate-500">Keep missing, not asked and not applicable responses distinct.</p></div><span className="rounded-full bg-sky-50 px-3 py-1 text-[10px] font-bold text-blue-800 dark:bg-sky-300/10 dark:text-sky-200">{fields.length} shown</span></div>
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
        <div className="flex items-start gap-3"><CircleHelp size={19} className="mt-0.5 text-blue-700 dark:text-sky-300" /><div><h2 className="font-extrabold text-slate-900 dark:text-white">Original 19-variable model input register</h2><p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">Verified direct responses and the CON24/CON25 construction are scored with original Scenario A mappings. Other constructed fields are passed as unavailable until their approved source questions and routing are collected.</p></div></div>
        <div className="mt-4 overflow-x-auto"><table className="w-full min-w-[700px] text-left text-xs"><thead><tr className="border-b border-sky-100 text-[10px] uppercase tracking-wide text-slate-500"><th className="p-2">Variable</th><th className="p-2">Research dimension</th><th className="p-2">Input readiness</th></tr></thead><tbody>{MODEL_INPUTS.map(item => <tr key={item.key} className="border-b border-slate-100 align-top dark:border-sky-300/10"><td className="p-2 font-mono font-bold">{item.key}</td><td className="p-2">{item.dimension}</td><td className="p-2 text-slate-600 dark:text-slate-300">{item.status}</td></tr>)}</tbody></table></div>
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-sky-100 pt-4 dark:border-sky-300/10"><div className="text-xs text-slate-500">Responses and calculated outputs are saved against the selected application. Unavailable values are never imputed.</div><button type="submit" disabled={running} className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-sky-500 to-blue-600 px-5 py-3 text-sm font-extrabold text-white disabled:opacity-60">{running ? <LoaderCircle size={17} className="animate-spin" /> : <CheckCircle2 size={17} />}{running ? "Calculating assessment…" : "Run Financial Inclusion Assessment"}</button></div>
      </Card>
    </form>

    {validationError && <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-sm text-rose-900">{validationError}</div>}
    {persistenceError && <div role="alert" className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-sm text-amber-950">{persistenceError}</div>}

    <section aria-labelledby="c02-overview" className="space-y-4">
      <div><div className="text-[10px] font-bold uppercase tracking-widest text-sky-600">Assessment results · same page</div><h2 id="c02-overview" className="mt-1 text-xl font-extrabold text-slate-900 dark:text-white">Financial Inclusion Overview</h2></div>
      <Card>
        <div className="grid gap-4 sm:grid-cols-3">
          <div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Application reference</div><div className="mt-1 font-extrabold">{caseId}</div></div>
          <div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Assessment status</div><div className="mt-1 font-extrabold">{result?.status.replace(/_/g, " ") || "Not run"}</div></div>
          <div><div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Customer profile</div><div className="mt-1 font-extrabold">{result?.profile?.profile_name || "Not assigned"}</div></div>
        </div>
        <p className="mt-4 rounded-xl border border-sky-100 bg-sky-50 p-3 text-xs leading-relaxed text-slate-700">{result?.message || "Run the assessment to calculate the supported customer-specific dimension scores."}</p>
      </Card>
    </section>

    <section aria-labelledby="c02-dimensions" className="space-y-4"><h2 id="c02-dimensions" className="text-xl font-extrabold text-slate-900 dark:text-white">Five-Dimension Insights</h2><div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">{DIMENSIONS.map(dimension => {
      const item = Object.values(result?.dimensions || {}).find(value => value.dimension === dimension);
      return <Card key={dimension}><div className="text-xs font-bold text-slate-700 dark:text-slate-200">{dimension}</div><div className="mt-3 text-xl font-extrabold">{formatScore(item?.score)}</div><div className="mt-1 text-[11px] text-slate-500">{item ? `${item.valid_item_count}/${item.minimum_valid_items} minimum valid items` : "No assessment calculated"}</div>{item?.unavailable_reason && <div className="mt-2 text-[11px] leading-relaxed text-amber-800 dark:text-amber-200">{item.unavailable_reason}</div>}</Card>;
    })}</div></section>

    <section aria-labelledby="c02-profile" className="space-y-4"><h2 id="c02-profile" className="text-xl font-extrabold text-slate-900 dark:text-white">Customer Inclusion Profile</h2><Card>{result?.profile ? <><p className="text-sm font-extrabold">{result.profile.profile_id} · {result.profile.profile_name} (cluster {result.profile.cluster_id})</p><p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-300">{result.profile.profile_description}</p><p className="mt-2 text-xs text-slate-500">Assigned by the existing Stage 2O-S K-Means k=5 model from the five Scenario A dimension scores.</p></> : <><p className="text-sm font-semibold">Profile not assigned.</p><p className="mt-1 text-xs text-slate-500">{result?.profile_unavailable_reason || "The original K-Means model requires all five dimension scores."}</p></>}</Card></section>

    <section aria-labelledby="c02-gaps" className="space-y-4"><h2 id="c02-gaps" className="text-xl font-extrabold text-slate-900 dark:text-white">Dimension-Level Inclusion Gaps</h2><Card><div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">{DIMENSIONS.map(dimension => {
      const feature = DIMENSION_FEATURE_BY_NAME[dimension];
      const dimensionResult = Object.values(result?.dimensions || {}).find(value => value.dimension === dimension);
      const gap = Object.values(result?.gaps || {}).find(value =>
        value.dimension_score_column === feature ||
        value.dimension === humanDimension(feature).toLowerCase(),
      );
      const scored = dimensionResult?.status === "scored";
      const score = scored ? dimensionResult?.score ?? null : null;
      const gapValue = scored ? gap?.cohort_relative_gap ?? null : null;
      const referenceMean = gap?.cohort_reference_mean ?? null;
      const direction = gap?.direction ?? "unavailable";
      return <div key={dimension} className="rounded-xl border border-sky-100 p-3">
        <div className="text-xs font-bold">{dimension}</div>
        <div className="mt-1 text-xs">Score: {formatScore(score)}</div>
        <div className="mt-1 text-xs">Reference mean: {referenceMean == null ? "Unavailable" : `${(referenceMean * 100).toFixed(1)}%`}</div>
        <div className="mt-1 text-xs">Signed gap: {gapValue == null ? "Unavailable" : `${gapValue >= 0 ? "+" : ""}${(gapValue * 100).toFixed(1)} percentage points`}</div>
        <div className="mt-1 text-xs">Position: {direction === "unavailable" ? "Unavailable" : direction === "equal" ? "At reference mean" : direction === "above" ? "Above reference mean" : "Below reference mean"}</div>
        <div className="mt-1 text-[11px] text-slate-500">{scored ? `Valid items: ${dimensionResult.valid_item_count}/${dimensionResult.minimum_valid_items} · scored` : `Valid items: ${dimensionResult?.valid_item_count ?? 0}/${dimensionResult?.minimum_valid_items ?? 2} · unavailable`}</div>
      </div>;
    })}</div><p className="mt-3 text-[11px] text-slate-500">Gaps are descriptive cohort comparisons, not thresholds, causal findings, or intervention effects.</p></Card></section>

    <section aria-labelledby="c02-shap" className="space-y-4"><h2 id="c02-shap" className="text-xl font-extrabold text-slate-900 dark:text-white">SHAP Explanations</h2><Card>{result?.shap.available ? <><p className="text-sm font-semibold">{result.shap.explanation}</p><p className="mt-2 text-xs text-slate-500">Explains the saved supervised MLP profile-class probability, not the K-Means assignment itself, an independent outcome, or a causal effect.</p></> : <><p className="text-sm font-semibold">Customer SHAP explanation unavailable.</p><p className="mt-1 text-xs text-slate-500">{result?.shap.reason || "A complete five-dimensional score is required before the saved five-feature explainer can be run."}</p></>}</Card></section>

    <section aria-labelledby="c02-recommendations" className="space-y-4"><h2 id="c02-recommendations" className="text-xl font-extrabold text-slate-900 dark:text-white">Recommendations</h2><Card>{result?.recommendations.length ? <div className="space-y-3">{result.recommendations.map(recommendation => <article key={recommendation.recommendation_id} className="rounded-xl border border-sky-100 p-4"><div className="flex flex-wrap items-center justify-between gap-2"><h3 className="text-sm font-extrabold">{recommendation.recommendation_title}</h3><span className="rounded-full bg-sky-50 px-2 py-1 text-[10px] font-bold">{recommendation.priority}</span></div><p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-300">{recommendation.recommendation_description}</p><p className="mt-2 text-xs"><b>Officer action:</b> {recommendation.suggested_bank_officer_action}</p><p className="mt-1 text-xs"><b>Customer guidance:</b> {recommendation.suggested_customer_guidance}</p><p className="mt-2 text-[11px] text-slate-500">{recommendation.recommendation_reason}</p></article>)}</div> : <p className="text-sm font-semibold">{result ? "No gap-triggered recommendations for the available scores." : "No recommendations generated before an assessment is run."}</p>}<p className="mt-3 text-[11px] text-slate-500">Rule-based decision support only; recommendations do not determine loan approval, creditworthiness, default risk, or intervention effectiveness.</p></Card></section>

    <div className="flex flex-wrap justify-between gap-3 pb-2"><Link to="/applicant-assessment?flow=assessment" className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-4 py-2 text-sm font-bold text-blue-800 dark:bg-navy-950 dark:text-sky-200"><ArrowLeft size={15} />Back to Step 1</Link>{stepNavigation}</div>
  </div>;
}

import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Cell,
} from "recharts";
import {
  AlertTriangle,
  ArrowRight,
  Briefcase,
  CheckCircle2,
  Download,
  FileText,
  HelpCircle,
  Loader2,
  ShieldCheck,
  Sliders,
  Sparkles,
} from "lucide-react";
import { apiDownload, apiGet, apiPost } from "../api/client";
import { useLoanCase } from "../context/LoanCaseContext";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import DataTable from "../components/DataTable";
import AssessmentProgressBar from "../components/AssessmentProgressBar";

const SECTIONS = [
  "Overview",
  "Dataset & Data Quality",
  "Model Performance",
  "Individual Assessment",
  "SHAP Explanation",
  "Capability Gaps",
  "What-if Analysis",
  "Methodology & Limitations",
] as const;

export default function FinancialWellbeingPage() {
  const [searchParams] = useSearchParams();
  const isAssessmentFlow = searchParams.get("flow") === "assessment";
  const { loanCase, recordFinancialWellbeing } = useLoanCase();
  const [activeSection, setActiveSection] = useState<(typeof SECTIONS)[number]>("Individual Assessment");
  const [overview, setOverview] = useState<any | null>(null);
  const [dataQuality, setDataQuality] = useState<any | null>(null);
  const [modelPerf, setModelPerf] = useState<any | null>(null);
  const [schema, setSchema] = useState<any | null>(null);

  const [answers, setAnswers] = useState<Record<string, any>>({});
  const [assessResult, setAssessResult] = useState<any | null>(null);
  const [loading, setLoading] = useState(false);
  const [initialLoading, setInitialLoading] = useState(true);
  const [tabLoading, setTabLoading] = useState(false);
  const [exportingType, setExportingType] = useState<"pdf" | "txt" | null>(null);
  const [whatIfLoading, setWhatIfLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Full What-If state
  const [whatIfChanges, setWhatIfChanges] = useState<Record<string, any>>({});
  const [whatIfResult, setWhatIfResult] = useState<any | null>(null);

  useEffect(() => {
    if (isAssessmentFlow) {
      setActiveSection("Individual Assessment");
    }
  }, [isAssessmentFlow]);

  useEffect(() => {
    let active = true;
    setInitialLoading(true);
    Promise.all([
      apiGet<any>("/api/financial-capability/overview"),
      apiGet<any>("/api/financial-capability/schema"),
    ])
      .then(([ov, sc]) => {
        if (!active) return;
        setOverview(ov);
        setSchema(sc);
      })
      .catch((err) => {
        if (!active) return;
        setError(
          `Unable to connect to the FinSight API (${err.message}). Make sure the API server is running on port 8000.`
        );
      })
      .finally(() => {
        if (active) setInitialLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (activeSection === "Dataset & Data Quality" && !dataQuality) {
      setTabLoading(true);
      apiGet<any>("/api/financial-capability/data-quality")
        .then(setDataQuality)
        .catch((err) => setError(`Unable to load data quality report (${err.message}).`))
        .finally(() => setTabLoading(false));
    } else if (activeSection === "Model Performance" && !modelPerf) {
      setTabLoading(true);
      apiGet<any>("/api/financial-capability/model-performance")
        .then(setModelPerf)
        .catch((err) => setError(`Unable to load model performance metrics (${err.message}).`))
        .finally(() => setTabLoading(false));
    }
  }, [activeSection, dataQuality, modelPerf]);

  function fillExample() {
    if (schema?.example_response) {
      setAnswers({ ...schema.example_response });
      setError(null);
    }
  }

  function clearAnswers() {
    setAnswers({});
    setAssessResult(null);
    setWhatIfResult(null);
    setError(null);
  }

  async function handleAssess(e?: React.FormEvent) {
    if (e) e.preventDefault();
    if (isAssessmentFlow && !loanCase.creditRisk) {
      setError(
        "Please complete Step 1 (Applicant Credit Risk Assessment) first before completing Step 3."
      );
      return;
    }
    if (isAssessmentFlow && !loanCase.financialInclusion) {
      setError(
        "Please complete Step 2 (Financial Inclusion Profiling & Gap Analytics) before completing Step 3."
      );
      return;
    }
    setError(null);
    setLoading(true);
    try {
      const res = await apiPost<any>("/api/financial-capability/assess", { response: answers });
      setAssessResult(res);
      const qList = Array.isArray(res.questions)
        ? res.questions.slice(0, 3).map((q: any) => (typeof q === "string" ? q : q.question || JSON.stringify(q)))
        : [];
      const gapArr = Array.isArray(res.gaps) ? res.gaps : [];
      const strengthCount = res.strengths
        ? Object.values(res.strengths).reduce((acc: number, v: any) => acc + (Array.isArray(v) ? v.length : 0), 0)
        : 0;
      const gapCount = gapArr.filter(
        (g: any) => String(g.status || "").toLowerCase() === "possible improvement area"
      ).length;
      recordFinancialWellbeing({
        predictedClass: res.prediction?.predicted_class || "—",
        confidence: res.prediction?.confidence || 0,
        lowConfidence: Boolean(res.prediction?.low_confidence),
        gapCount,
        strengthCount,
        topQuestions: qList,
      });
    } catch (err: any) {
      setError(err.message || "Assessment failed.");
    } finally {
      setLoading(false);
    }
  }

  async function handleExport(format: "pdf" | "txt") {
    setError(null);
    setExportingType(format);
    try {
      await apiDownload(
        `/api/financial-capability/export/${format}`,
        { response: answers },
        `financial_wellbeing_assessment.${format}`
      );
    } catch (err: any) {
      setError(err.message || `Failed to export ${format.toUpperCase()} report.`);
    } finally {
      setExportingType(null);
    }
  }

  async function handleRunWhatIf() {
    setError(null);
    setWhatIfLoading(true);
    try {
      const res = await apiPost<any>("/api/financial-capability/what-if", {
        response: answers,
        changes: whatIfChanges,
      });
      setWhatIfResult(res);
    } catch (err: any) {
      setError(err.message || "What-If simulation failed.");
    } finally {
      setWhatIfLoading(false);
    }
  }

  const specs: any[] = schema?.specs || [];
  const groups = Array.from(new Set(specs.map((s) => s.group)));

  const selectedModelKey: string | undefined = overview?.metadata?.selected_model;
  const overviewValidRows: number | undefined =
    overview?.metadata?.dataset?.validation?.n_valid_target_rows ??
    overview?.metadata?.dataset?.validation?.n_rows;
  const overviewFeatureCount: number | undefined = overview?.metadata?.features?.n_features;
  const overviewTestMacroF1: number | undefined =
    selectedModelKey && overview?.metadata?.test_metrics?.[selectedModelKey]
      ? overview.metadata.test_metrics[selectedModelKey].macro_f1
      : undefined;

  const guidanceRows: { area: string; guidance: string }[] =
    assessResult?.guidance && typeof assessResult.guidance === "object" && !Array.isArray(assessResult.guidance)
      ? Object.entries(assessResult.guidance).map(([area, text]) => ({
          area,
          guidance: String(text),
        }))
      : Array.isArray(assessResult?.guidance)
      ? assessResult.guidance.map((g: any) =>
          typeof g === "string" ? { area: "General", guidance: g } : g
        )
      : [];

  const strengthsEntries: [string, string[]][] =
    assessResult?.strengths && typeof assessResult.strengths === "object" && !Array.isArray(assessResult.strengths)
      ? Object.entries(assessResult.strengths).map(([area, items]) => [
          area,
          Array.isArray(items) ? items.map(String) : [],
        ])
      : [];

  const resilienceItems: any[] = Array.isArray(assessResult?.resilience)
    ? assessResult.resilience
    : [];

  const capabilityGaps: any[] = Array.isArray(assessResult?.gaps) ? assessResult.gaps : [];

  const probData = assessResult?.prediction?.probabilities
    ? Object.entries(assessResult.prediction.probabilities).map(([k, v]) => ({
        band: k,
        probability: Number(v) * 100,
      }))
    : [];

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      <AssessmentProgressBar currentStep={3} />
      <PageHeader
        eyebrow="Step 3 of 3 · Component 03 · Supporting Context"
        title="Explainable Financial Well-being Assessment"
        subtitle="Evaluate saving habits, budgeting, financial knowledge, and resilience to provide bank officers with structured, human-led lending context."
      />

      {/* Section Pills */}
      <div className="flex flex-wrap gap-2">
        {SECTIONS.map((sec) => (
          <button
            key={sec}
            type="button"
            onClick={() => setActiveSection(sec)}
            className={`rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
              activeSection === sec
                ? "bg-gradient-to-r from-blue-700 to-sky-500 text-white shadow-sm"
                : "border border-sky-200 bg-white text-slate-700 hover:bg-sky-50"
            }`}
          >
            {sec}
          </button>
        ))}
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      )}

      {activeSection === "Overview" && (
        initialLoading ? (
          <div className="flex items-center gap-2 rounded-2xl border border-sky-100 bg-white p-6 text-sm text-slate-600">
            <Loader2 className="h-4 w-4 animate-spin text-blue-600" />
            Loading component overview and model metadata...
          </div>
        ) : overview ? (
          <div className="space-y-6">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <MetricCard
                label="Selected Model"
                value={selectedModelKey || "—"}
                tone="blue"
                icon={<Briefcase className="h-4 w-4" />}
              />
              <MetricCard
                label="Valid Dataset Rows"
                value={overviewValidRows !== undefined ? overviewValidRows.toLocaleString() : "—"}
                subtext={
                  overview.metadata?.dataset?.validation?.n_rows
                    ? `of ${overview.metadata.dataset.validation.n_rows.toLocaleString()} raw rows`
                    : undefined
                }
                tone="sky"
              />
              <MetricCard
                label="Approved Features"
                value={overviewFeatureCount !== undefined ? String(overviewFeatureCount) : "—"}
                tone="blue"
              />
              <MetricCard
                label="Test Macro-F1"
                value={overviewTestMacroF1 !== undefined ? Number(overviewTestMacroF1).toFixed(4) : "—"}
                tone="sky"
              />
            </div>
            <div className="rounded-2xl border border-sky-200 bg-sky-50/70 p-5 text-sm text-slate-700">
              <strong>Bank Loan Notice:</strong> {overview.bank_loan_notice}
            </div>
          </div>
        ) : (
          <div className="rounded-2xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
            Overview metadata is currently unavailable. Verify that the FastAPI server is running.
          </div>
        )
      )}

      {activeSection === "Dataset & Data Quality" && (
        tabLoading && !dataQuality ? (
          <div className="flex items-center gap-2 rounded-2xl border border-sky-100 bg-white p-6 text-sm text-slate-600">
            <Loader2 className="h-4 w-4 animate-spin text-blue-600" />
            Loading dataset and data quality report...
          </div>
        ) : dataQuality ? (
          <div className="space-y-6">
            <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
              <h3 className="text-base font-bold text-slate-900">Data Dictionary</h3>
              <DataTable rows={dataQuality.data_dictionary || []} maxRows={60} />
            </div>
          </div>
        ) : (
          <div className="rounded-2xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
            Data quality metadata could not be loaded.
          </div>
        )
      )}

      {activeSection === "Model Performance" && (
        tabLoading && !modelPerf ? (
          <div className="flex items-center gap-2 rounded-2xl border border-sky-100 bg-white p-6 text-sm text-slate-600">
            <Loader2 className="h-4 w-4 animate-spin text-blue-600" />
            Loading held-out model performance metrics...
          </div>
        ) : modelPerf ? (
          <div className="space-y-6">
            <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
              <h3 className="text-base font-bold text-slate-900">
                Model Metadata &amp; Held-Out Metrics
              </h3>
              <pre className="max-h-96 overflow-auto rounded-2xl bg-slate-900 p-4 text-xs text-sky-200">
                {JSON.stringify(modelPerf.metadata?.test_metrics || modelPerf.metadata, null, 2)}
              </pre>
            </div>
          </div>
        ) : (
          <div className="rounded-2xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
            Model performance metrics could not be loaded.
          </div>
        )
      )}

      {activeSection === "Individual Assessment" && (
        <div className="space-y-6">
          <form
            onSubmit={handleAssess}
            className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-6"
          >
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-sky-100 pb-4">
              <div>
                <h3 className="text-lg font-bold text-slate-900">
                  Loan Applicant Financial Capability Questionnaire
                </h3>
                <p className="text-xs text-slate-500">
                  Fill in applicant responses or load the illustrative example to evaluate well-being.
                </p>
              </div>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={fillExample}
                  className="rounded-xl border border-sky-200 bg-sky-50 px-3.5 py-2 text-xs font-semibold text-blue-700 hover:bg-sky-100"
                >
                  Use Example Answers
                </button>
                <button
                  type="button"
                  onClick={clearAnswers}
                  className="rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-600 hover:bg-slate-50"
                >
                  Clear Answers
                </button>
              </div>
            </div>

            {groups.map((grp) => (
              <div key={grp} className="space-y-3">
                <h4 className="text-xs font-bold uppercase tracking-wider text-blue-700 border-b border-sky-100 pb-1">
                  {grp}
                </h4>
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                  {specs
                    .filter((s) => s.group === grp)
                    .map((spec) => (
                      <div key={spec.name}>
                        <label className="block text-xs font-semibold text-slate-700 mb-1">
                          {spec.label}
                        </label>
                        <select
                          value={
                            answers[spec.name] === undefined || answers[spec.name] === null
                              ? ""
                              : String(answers[spec.name])
                          }
                          onChange={(e) =>
                            setAnswers((prev) => ({
                              ...prev,
                              [spec.name]: e.target.value === "" ? null : Number(e.target.value),
                            }))
                          }
                          className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-xs"
                        >
                          {spec.options.map((opt: any) => (
                            <option
                              key={String(opt.value)}
                              value={opt.value === null ? "" : String(opt.value)}
                            >
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </div>
                    ))}
                </div>
              </div>
            ))}

            <div className="flex justify-end">
              <button
                type="submit"
                disabled={loading}
                className="rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-6 py-3 text-sm font-bold text-white shadow-md hover:from-blue-800 hover:to-sky-600 disabled:opacity-60"
              >
                {loading ? "Evaluating..." : "Assess Financial Well-being"}
              </button>
            </div>
          </form>

          {assessResult && (
            <div className="space-y-6">
              <div className="grid gap-4 sm:grid-cols-3">
                <MetricCard
                  label="Predicted Well-being Band"
                  value={assessResult.prediction.predicted_class}
                  tone={
                    assessResult.prediction.predicted_class === "High"
                      ? "emerald"
                      : assessResult.prediction.predicted_class === "Medium"
                      ? "amber"
                      : "rose"
                  }
                />
                <MetricCard
                  label="Model Confidence"
                  value={`${(assessResult.prediction.confidence * 100).toFixed(1)}%`}
                  subtext={
                    assessResult.prediction.low_confidence ? "Low confidence (<50%)" : "Confident"
                  }
                  tone="blue"
                />
                <div className="flex items-center justify-end gap-2 rounded-2xl border border-sky-200 bg-white p-4">
                  <button
                    type="button"
                    disabled={exportingType !== null}
                    onClick={() => handleExport("txt")}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-sky-50 px-3 py-2 text-xs font-semibold text-blue-700 hover:bg-sky-100 disabled:opacity-60"
                  >
                    <Download className="h-3.5 w-3.5" />
                    {exportingType === "txt" ? "Exporting..." : "TXT"}
                  </button>
                  <button
                    type="button"
                    disabled={exportingType !== null}
                    onClick={() => handleExport("pdf")}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-blue-700 px-3 py-2 text-xs font-semibold text-white hover:bg-blue-800 disabled:opacity-60"
                  >
                    <FileText className="h-3.5 w-3.5" />
                    {exportingType === "pdf" ? "Generating PDF..." : "PDF Report"}
                  </button>
                </div>
              </div>

              <div className="grid gap-6 lg:grid-cols-2">
                <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm">
                  <h4 className="text-base font-bold text-slate-900 mb-3">
                    Class Probability Distribution (%)
                  </h4>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={probData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="band" />
                        <YAxis domain={[0, 100]} />
                        <Tooltip />
                        <Bar dataKey="probability" fill="#0284c7" radius={[6, 6, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm">
                  <div className="flex items-center gap-2 mb-3">
                    <Sparkles className="h-4 w-4 text-blue-600" />
                    <h4 className="text-base font-bold text-slate-900">
                      Top Local SHAP Drivers ({assessResult.local_explanation?.class_name})
                    </h4>
                  </div>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={(assessResult.local_explanation?.table || []).slice(0, 7)}
                        layout="vertical"
                        margin={{ left: 95 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis type="number" tick={{ fontSize: 11 }} />
                        <YAxis
                          type="category"
                          dataKey="feature"
                          width={120}
                          tick={{ fontSize: 11 }}
                        />
                        <Tooltip />
                        <Bar dataKey="shap_value">
                          {(assessResult.local_explanation?.table || [])
                            .slice(0, 7)
                            .map((entry: any, i: number) => (
                              <Cell
                                key={i}
                                fill={entry.shap_value >= 0 ? "#0284c7" : "#e11d48"}
                              />
                            ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              {/* Local SHAP Narrative Summary */}
              {Array.isArray(assessResult.local_explanation?.narrative) &&
                assessResult.local_explanation.narrative.length > 0 && (
                  <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-2.5">
                    <h4 className="text-sm font-bold text-slate-900">
                      Key Model Attribution Factors (SHAP Narrative)
                    </h4>
                    <ul className="list-disc pl-5 space-y-1 text-xs text-slate-700">
                      {assessResult.local_explanation.narrative.map((line: string, idx: number) => (
                        <li key={idx}>{line}</li>
                      ))}
                    </ul>
                    <p className="text-[11px] text-slate-500">
                      SHAP values reflect how each questionnaire input shifted the model output, not
                      causal proof or verified financial facts.
                    </p>
                  </div>
                )}

              {/* Financial Capability Profile (4 Dimensions — Rule-Based) */}
              <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
                <div>
                  <h4 className="text-base font-bold text-slate-900">
                    Financial Capability Profile (4 Dimensions · Rule-Based)
                  </h4>
                  <p className="text-xs text-slate-500">
                    Evaluated independently of the ML prediction using fixed codebook rules.
                  </p>
                </div>
                <div className="grid gap-4 md:grid-cols-2">
                  {capabilityGaps.map((gap: any) => {
                    const dimStrengths =
                      strengthsEntries.find(([area]) => area === gap.area)?.[1] || [];
                    const isGap = gap.status === "Possible improvement area";
                    const isInsufficient = gap.status === "Insufficient information";
                    return (
                      <div
                        key={gap.area}
                        className="rounded-2xl border border-sky-100 bg-sky-50/30 p-4 space-y-2.5"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-sm font-bold text-slate-900">{gap.area}</span>
                          <span
                            className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                              isGap
                                ? "bg-amber-100 text-amber-800"
                                : isInsufficient
                                ? "bg-slate-200 text-slate-700"
                                : "bg-emerald-100 text-emerald-800"
                            }`}
                          >
                            {gap.status}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-500">
                          Answered {gap.answered_count}/{gap.total_indicators} indicators
                          {gap.strength ? ` · ${gap.strength}` : ""}
                        </div>
                        {dimStrengths.length > 0 && (
                          <div className="space-y-1">
                            <div className="text-[11px] font-bold text-emerald-700">Strengths</div>
                            <ul className="list-disc pl-4 text-xs text-slate-700 space-y-0.5">
                              {dimStrengths.map((s, i) => (
                                <li key={i}>{s}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                        {Array.isArray(gap.reasons) && gap.reasons.length > 0 && (
                          <div className="space-y-1">
                            <div className="text-[11px] font-bold text-amber-800">
                              Improvement Signals
                            </div>
                            <ul className="list-disc pl-4 text-xs text-slate-700 space-y-0.5">
                              {gap.reasons.map((r: string, i: number) => (
                                <li key={i}>{r}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Financial Resilience Assessment (6 Indicators) */}
              <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
                <div className="flex items-center gap-2">
                  <ShieldCheck className="h-4 w-4 text-blue-600" />
                  <div>
                    <h4 className="text-base font-bold text-slate-900">
                      Financial Resilience Indicators (6 Indicators)
                    </h4>
                    <p className="text-xs text-slate-500">
                      Self-reported resilience signals presented individually without an unsupported
                      composite score.
                    </p>
                  </div>
                </div>
                {resilienceItems.length === 0 ? (
                  <p className="text-xs text-slate-500">No resilience indicators returned.</p>
                ) : (
                  <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                    {resilienceItems.map((item: any) => {
                      const status = String(item.status || "Not provided");
                      const badgeCls =
                        status === "Supportive"
                          ? "bg-emerald-100 text-emerald-800"
                          : status === "Watch"
                          ? "bg-amber-100 text-amber-800"
                          : "bg-slate-200 text-slate-700";
                      return (
                        <div
                          key={item.variable || item.indicator}
                          className="rounded-2xl border border-sky-100 bg-sky-50/30 p-4 space-y-1.5"
                        >
                          <div className="flex items-start justify-between gap-2">
                            <span className="text-xs font-bold text-slate-900">
                              {item.indicator}
                            </span>
                            <span
                              className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-bold ${badgeCls}`}
                            >
                              {status}
                            </span>
                          </div>
                          <div className="text-xs font-semibold text-blue-800">
                            {item.applicant_response || "Not answered"}
                          </div>
                          <p className="text-[11px] text-slate-600">{item.officer_note}</p>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Connected Loan Case Workflow Banner */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-emerald-200 bg-emerald-50/70 px-5 py-4 text-xs">
                <div className="space-y-0.5 text-slate-800">
                  <div className="font-bold text-emerald-800">
                    Step 3 Complete · Financial Well-being saved to Loan Case{" "}
                    <strong>{loanCase.applicantReference}</strong>
                  </div>
                  <p className="text-slate-600">
                    {loanCase.creditRisk && loanCase.financialInclusion
                      ? "All 3 assessment steps are complete. Review the combined dossier and record the final loan decision."
                      : "Review the combined dossier to finalize or complete any remaining steps."}
                  </p>
                </div>
                <Link
                  to="/dashboard#decision"
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 font-bold text-white shadow-sm hover:bg-emerald-700"
                >
                  Open Combined Loan Decision Dossier
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>

              {/* Officer Guidance & Questions */}
              <div className="grid gap-6 lg:grid-cols-2">
                <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
                  <div className="flex items-center gap-2 text-base font-bold text-slate-900">
                    <CheckCircle2 className="h-4 w-4 text-blue-600" />
                    Bank Officer Guidance
                  </div>
                  {guidanceRows.length === 0 ? (
                    <p className="text-xs text-slate-500">No guidance items generated.</p>
                  ) : (
                    <DataTable rows={guidanceRows} />
                  )}
                </div>
                <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
                  <div className="flex items-center gap-2 text-base font-bold text-slate-900">
                    <HelpCircle className="h-4 w-4 text-sky-600" />
                    Suggested Officer Follow-up Questions
                  </div>
                  <DataTable
                    rows={
                      Array.isArray(assessResult.questions)
                        ? assessResult.questions.map((q: any) =>
                            typeof q === "string" ? { question: q } : q
                          )
                        : []
                    }
                  />
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {activeSection === "SHAP Explanation" && (
        <div className="space-y-6">
          <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
            <h3 className="text-base font-bold text-slate-900">
              Individual Applicant SHAP Explanation
            </h3>
            {assessResult ? (
              <div className="space-y-4">
                {Array.isArray(assessResult.local_explanation?.narrative) &&
                  assessResult.local_explanation.narrative.length > 0 && (
                    <ul className="list-disc pl-5 space-y-1 text-xs text-slate-700">
                      {assessResult.local_explanation.narrative.map((line: string, i: number) => (
                        <li key={i}>{line}</li>
                      ))}
                    </ul>
                  )}
                <DataTable rows={assessResult.local_explanation?.table || []} />
              </div>
            ) : (
              <p className="text-sm text-slate-500">
                Submit an Individual Assessment first to inspect local SHAP attributions.
              </p>
            )}
          </div>

          {Array.isArray(assessResult?.global_importance) &&
            assessResult.global_importance.length > 0 && (
              <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
                <h3 className="text-base font-bold text-slate-900">
                  Global SHAP Feature Importance (Held-Out Test Sample)
                </h3>
                <DataTable rows={assessResult.global_importance} maxRows={31} />
              </div>
            )}
        </div>
      )}

      {activeSection === "Capability Gaps" && (
        <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-6">
          <h3 className="text-base font-bold text-slate-900">
            Identified Capability Gaps, Strengths &amp; Resilience
          </h3>
          {assessResult ? (
            <div className="space-y-6">
              <div className="space-y-2">
                <h4 className="text-xs font-bold uppercase tracking-wider text-blue-800">
                  Capability Assessment by Dimension
                </h4>
                <DataTable
                  rows={capabilityGaps.map((g: any) => ({
                    dimension: g.area,
                    status: g.status,
                    signal: g.strength || "—",
                    answered: `${g.answered_count}/${g.total_indicators}`,
                    reasons: Array.isArray(g.reasons) && g.reasons.length > 0 ? g.reasons.join("; ") : "None",
                  }))}
                />
              </div>

              <div className="space-y-2">
                <h4 className="text-xs font-bold uppercase tracking-wider text-emerald-800">
                  Observed Financial Capability Strengths
                </h4>
                <DataTable
                  rows={strengthsEntries.map(([area, items]) => ({
                    dimension: area,
                    strengths: items.length > 0 ? items.join("; ") : "No strengths triggered",
                  }))}
                />
              </div>

              <div className="space-y-2">
                <h4 className="text-xs font-bold uppercase tracking-wider text-blue-800">
                  Financial Resilience Indicators (6)
                </h4>
                <DataTable
                  rows={resilienceItems.map((r: any) => ({
                    indicator: r.indicator,
                    status: r.status,
                    response: r.applicant_response,
                    officer_note: r.officer_note,
                  }))}
                />
              </div>
            </div>
          ) : (
            <p className="text-sm text-slate-500">
              Submit an Individual Assessment first to inspect capability gaps, strengths, and
              resilience indicators.
            </p>
          )}
        </div>
      )}

      {activeSection === "What-if Analysis" && (
        <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-5">
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-blue-600" />
            <h3 className="text-base font-bold text-slate-900">What-If Simulation Lab</h3>
          </div>
          {Object.keys(answers).length === 0 ? (
            <p className="text-sm text-slate-500">
              Load example answers or submit the Individual Assessment form first to run a What-If
              simulation.
            </p>
          ) : (
            <>
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {(schema?.changeable_specs || []).slice(0, 6).map((spec: any) => (
                  <div key={spec.name}>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">
                      {spec.label}
                    </label>
                    <select
                      value={
                        whatIfChanges[spec.name] === undefined || whatIfChanges[spec.name] === null
                          ? ""
                          : String(whatIfChanges[spec.name])
                      }
                      onChange={(e) =>
                        setWhatIfChanges((prev) => ({
                          ...prev,
                          [spec.name]: e.target.value === "" ? null : Number(e.target.value),
                        }))
                      }
                      className="w-full rounded-xl border border-sky-200 bg-sky-50/40 px-3 py-2 text-xs"
                    >
                      {spec.options.map((opt: any) => (
                        <option
                          key={String(opt.value)}
                          value={opt.value === null ? "" : String(opt.value)}
                        >
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                ))}
              </div>
              <button
                type="button"
                disabled={whatIfLoading}
                onClick={handleRunWhatIf}
                className="rounded-xl bg-blue-700 px-5 py-2.5 text-xs font-bold text-white hover:bg-blue-800 disabled:opacity-60"
              >
                {whatIfLoading ? "Simulating..." : "Run What-If Simulation"}
              </button>

              {whatIfResult && (
                <div className="grid gap-4 sm:grid-cols-3 pt-2">
                  <MetricCard
                    label="Original Band"
                    value={whatIfResult.original.predicted_class}
                    subtext={`Confidence ${(whatIfResult.original.confidence * 100).toFixed(1)}%`}
                    tone="blue"
                  />
                  <MetricCard
                    label="Simulated Band"
                    value={whatIfResult.what_if.predicted_class}
                    subtext={`Confidence ${(whatIfResult.what_if.confidence * 100).toFixed(1)}%`}
                    tone="sky"
                  />
                  <MetricCard
                    label="Band Transition"
                    value={whatIfResult.class_changed ? "Changed" : "Unchanged"}
                    tone={whatIfResult.class_changed ? "emerald" : "blue"}
                  />
                </div>
              )}
            </>
          )}
        </div>
      )}

      {activeSection === "Methodology & Limitations" && (
        <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3 text-sm text-slate-700">
          <h3 className="text-base font-bold text-slate-900">Methodology &amp; Policy Scope</h3>
          <p>{overview?.disclaimer}</p>
          <p>
            Trained on CFPB National Financial Well-Being Survey (NFWBS 2016) public survey data
            with strict exclusion of administrative, outcome-adjacent, and sensitive demographic
            attributes.
          </p>
        </div>
      )}
    </div>
  );
}

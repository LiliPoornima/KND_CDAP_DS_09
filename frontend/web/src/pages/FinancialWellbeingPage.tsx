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
  ArrowRight,
  Briefcase,
  CheckCircle2,
  Download,
  FileText,
  HelpCircle,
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
    apiGet<any>("/api/financial-capability/overview")
      .then(setOverview)
      .catch((err) =>
        setError(
          `Unable to connect to the FinSight API (${err.message}). Make sure the API server is running on port 8000.`
        )
      );
    apiGet<any>("/api/financial-capability/schema")
      .then(setSchema)
      .catch((err) =>
        setError(
          `Unable to load questionnaire schema (${err.message}). Start the API server: python -m uvicorn frontend.api.server:app --host 127.0.0.1 --port 8000`
        )
      );
  }, []);

  useEffect(() => {
    if (activeSection === "Dataset & Data Quality" && !dataQuality) {
      apiGet<any>("/api/financial-capability/data-quality").then(setDataQuality).catch(() => {});
    } else if (activeSection === "Model Performance" && !modelPerf) {
      apiGet<any>("/api/financial-capability/model-performance").then(setModelPerf).catch(() => {});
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
      recordFinancialWellbeing({
        predictedClass: res.prediction?.predicted_class || "—",
        confidence: res.prediction?.confidence || 0,
        lowConfidence: Boolean(res.prediction?.low_confidence),
        gapCount: gapArr.filter((g: any) => String(g.status || "").toLowerCase().includes("gap")).length,
        strengthCount,
        topQuestions: qList,
      });
    } catch (err: any) {
      setError(err.message || "Assessment failed.");
    } finally {
      setLoading(false);
    }
  }

  async function handleRunWhatIf() {
    setError(null);
    try {
      const res = await apiPost<any>("/api/financial-capability/what-if", {
        response: answers,
        changes: whatIfChanges,
      });
      setWhatIfResult(res);
    } catch (err: any) {
      setError(err.message);
    }
  }

  const specs: any[] = schema?.specs || [];
  const groups = Array.from(new Set(specs.map((s) => s.group)));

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
        <div className="rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error}
        </div>
      )}

      {activeSection === "Overview" && overview && (
        <div className="space-y-6">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              label="Selected Model"
              value={overview.metadata?.selected_model || "—"}
              tone="blue"
              icon={<Briefcase className="h-4 w-4" />}
            />
            <MetricCard
              label="Dataset Rows"
              value={overview.metadata?.dataset?.n_rows?.toLocaleString() || "—"}
              tone="sky"
            />
            <MetricCard
              label="Features Used"
              value={overview.metadata?.features?.n_selected || "—"}
              tone="blue"
            />
            <MetricCard
              label="Test Macro-F1"
              value={
                overview.metadata?.test_metrics?.macro_f1 !== undefined
                  ? Number(overview.metadata.test_metrics.macro_f1).toFixed(4)
                  : "—"
              }
              tone="sky"
            />
          </div>
          <div className="rounded-2xl border border-sky-200 bg-sky-50/70 p-5 text-sm text-slate-700">
            <strong>Bank Loan Notice:</strong> {overview.bank_loan_notice}
          </div>
        </div>
      )}

      {activeSection === "Dataset & Data Quality" && dataQuality && (
        <div className="space-y-6">
          <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
            <h3 className="text-base font-bold text-slate-900">Data Dictionary</h3>
            <DataTable rows={dataQuality.data_dictionary || []} maxRows={60} />
          </div>
        </div>
      )}

      {activeSection === "Model Performance" && modelPerf && (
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
                    onClick={() =>
                      apiDownload(
                        "/api/financial-capability/export/txt",
                        { response: answers },
                        "financial_wellbeing_assessment.txt"
                      )
                    }
                    className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-sky-50 px-3 py-2 text-xs font-semibold text-blue-700 hover:bg-sky-100"
                  >
                    <Download className="h-3.5 w-3.5" />
                    TXT
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      apiDownload(
                        "/api/financial-capability/export/pdf",
                        { response: answers },
                        "financial_wellbeing_assessment.pdf"
                      )
                    }
                    className="inline-flex items-center gap-1.5 rounded-xl bg-blue-700 px-3 py-2 text-xs font-semibold text-white hover:bg-blue-800"
                  >
                    <FileText className="h-3.5 w-3.5" />
                    PDF Report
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
                  <DataTable
                    rows={
                      Array.isArray(assessResult.guidance)
                        ? assessResult.guidance.map((g: any) =>
                            typeof g === "string" ? { guidance: g } : g
                          )
                        : []
                    }
                  />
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
        <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
          <h3 className="text-base font-bold text-slate-900">
            Local &amp; Global SHAP Explanations
          </h3>
          {assessResult ? (
            <DataTable rows={assessResult.local_explanation?.table || []} />
          ) : (
            <p className="text-sm text-slate-500">
              Submit an Individual Assessment first to inspect local SHAP attributions.
            </p>
          )}
        </div>
      )}

      {activeSection === "Capability Gaps" && (
        <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
          <h3 className="text-base font-bold text-slate-900">
            Identified Capability Gaps &amp; Strengths
          </h3>
          {assessResult ? (
            <div className="space-y-4">
              <DataTable rows={assessResult.gaps || []} />
              <DataTable rows={assessResult.strengths || []} />
            </div>
          ) : (
            <p className="text-sm text-slate-500">
              Submit an Individual Assessment first to inspect capability gaps and strengths.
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
                onClick={handleRunWhatIf}
                className="rounded-xl bg-blue-700 px-5 py-2.5 text-xs font-bold text-white hover:bg-blue-800"
              >
                Run What-If Simulation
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

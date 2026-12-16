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
  Legend,
} from "recharts";
import { ArrowRight, FileText, Globe, Smartphone, Sparkles, Users } from "lucide-react";
import { apiDownload, apiGet, apiPost } from "../api/client";
import { useLoanCase } from "../context/LoanCaseContext";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import DataTable from "../components/DataTable";
import AssessmentProgressBar from "../components/AssessmentProgressBar";
import NextStepReminderModal from "../components/NextStepReminderModal";

const STAKEHOLDER_TABS = [
  "Overview",
  "Individual Assessment",
  "Gap Analysis",
  "Economy Distribution",
  "Regional Subgroups",
] as const;

const RESEARCH_TABS = [
  "Dataset & Quality",
  "Dimension Construction",
  "K-Means Profiles",
  "Held-Out Validation",
  "Supervised Models",
  "SHAP Explainability",
] as const;

export default function FinancialInclusionPage() {
  const [searchParams] = useSearchParams();
  const isAssessmentFlow = searchParams.get("flow") === "assessment";
  const { loanCase, recordFinancialInclusion } = useLoanCase();
  const [audience, setAudience] = useState<"stakeholder" | "research">("stakeholder");
  const [sTab, setSTab] = useState<(typeof STAKEHOLDER_TABS)[number]>(() =>
    isAssessmentFlow ? "Individual Assessment" : "Overview"
  );
  const [rTab, setRTab] = useState<(typeof RESEARCH_TABS)[number]>("Dataset & Quality");

  const [overview, setOverview] = useState<any | null>(null);
  const [schema, setSchema] = useState<any | null>(null);
  const [formValues, setFormValues] = useState<Record<string, number | null>>({});
  const [indResult, setIndResult] = useState<any | null>(null);
  const [indLoading, setIndLoading] = useState(false);
  const [showNextReminder, setShowNextReminder] = useState(false);

  const [gapScope, setGapScope] = useState("All respondents");
  const [gapValue, setGapValue] = useState("");
  const [gaps, setGaps] = useState<any | null>(null);

  const [selectedEconomy, setSelectedEconomy] = useState("");
  const [distribution, setDistribution] = useState<any | null>(null);

  const [selectedRegion, setSelectedRegion] = useState("");
  const [subgroups, setSubgroups] = useState<any | null>(null);

  const [research, setResearch] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (isAssessmentFlow) {
      setAudience("stakeholder");
      setSTab("Individual Assessment");
    }
  }, [isAssessmentFlow]);

  useEffect(() => {
    apiGet<any>("/api/financial-inclusion/overview")
      .then((d) => {
        setOverview(d);
        setError(null);
      })
      .catch((e) => setError(e.message));
    apiGet<any>("/api/financial-inclusion/individual/schema")
      .then((s) => {
        setSchema(s);
        const init: Record<string, null> = {};
        for (const f of s.fields || []) init[f.key] = null;
        setFormValues(init);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (sTab === "Gap Analysis") {
      const q = new URLSearchParams({ scope: gapScope });
      if (gapValue) q.set("value", gapValue);
      apiGet<any>(`/api/financial-inclusion/gaps?${q.toString()}`)
        .then((d) => {
          setGaps(d);
          setError(null);
        })
        .catch((e) => setError(e.message));
    } else if (sTab === "Economy Distribution") {
      const q = selectedEconomy ? `?economy=${encodeURIComponent(selectedEconomy)}` : "";
      apiGet<any>(`/api/financial-inclusion/distribution${q}`)
        .then((d) => {
          setDistribution(d);
          setError(null);
          if (!selectedEconomy && d.selected_economy) setSelectedEconomy(d.selected_economy);
        })
        .catch((e) => setError(e.message));
    } else if (sTab === "Regional Subgroups") {
      const q = selectedRegion ? `?region=${encodeURIComponent(selectedRegion)}` : "";
      apiGet<any>(`/api/financial-inclusion/subgroups${q}`)
        .then((d) => {
          setSubgroups(d);
          setError(null);
          if (!selectedRegion && d.selected_region) setSelectedRegion(d.selected_region);
        })
        .catch((e) => setError(e.message));
    }
  }, [sTab, gapScope, gapValue, selectedEconomy, selectedRegion]);

  useEffect(() => {
    if (audience === "research" && !research) {
      apiGet<any>("/api/financial-inclusion/research")
        .then((d) => {
          setResearch(d);
          setError(null);
        })
        .catch((e) => setError(e.message));
    }
  }, [audience, research]);

  async function handleAssessIndividual(e: React.FormEvent) {
    e.preventDefault();
    if (isAssessmentFlow && !loanCase.creditRisk) {
      setError(
        "Please complete Step 1 (Applicant Credit Risk Assessment) first before completing Step 2."
      );
      return;
    }
    setIndLoading(true);
    setError(null);
    try {
      const res = await apiPost<any>("/api/financial-inclusion/individual/assess", formValues);
      setIndResult(res);
      if (res?.result?.status === "success") {
        recordFinancialInclusion({
          profileName: res.result.profile?.profile_name || "Profile Assigned",
          clusterId: res.result.profile?.cluster_id ?? "—",
          dimensionScores: res.result.dimension_scores || {},
          suggestedActionsCount: res.result.explanation?.suggested_actions?.length || 0,
        });
        if (!loanCase.financialWellbeing) {
          setShowNextReminder(true);
        }
      }
    } catch (err: any) {
      setError(err.message);
    } finally {
      setIndLoading(false);
    }
  }

  function fillExampleInclusion() {
    setFormValues({
      con1: 1,
      internet_use: 1,
      account: 1,
      anydigpayment: 1,
      con18: 1,
      saved: 0,
      fin24a: 2,
      fin24b: 2,
    });
  }

  const indData = indResult?.result;
  const dimChartData = indData?.dimension_scores
    ? Object.entries(indData.dimension_scores).map(([k, v]) => ({
        dimension: k.replace("score_", "").replace(/_/g, " "),
        score: v === null ? 0 : Number(v),
      }))
    : [];

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      <NextStepReminderModal
        open={showNextReminder}
        onClose={() => setShowNextReminder(false)}
        title="Inclusion Profile Recorded — Final Support Step"
        description={`Step 2 (Additional Support) is complete for ${loanCase.applicantReference}. Proceed to the final supporting assessment before making your final loan decision:`}
        upcomingSteps={[
          {
            label: "Step 3 (Final)",
            title: "Explainable Financial Well-being Assessment",
            note: "Additional support: saving habits, budgeting capability gaps, and officer guidance.",
          },
        ]}
        primaryLabel="Move to Step 3: Financial Well-being"
        primaryTo="/financial-wellbeing?flow=assessment"
      />
      <AssessmentProgressBar currentStep={2} />
      <PageHeader
        eyebrow="Step 2 of 3 · Component 02 · Supporting Context"
        title="Financial Inclusion Profiling & Gap Analytics"
        subtitle="Five-dimensional financial inclusion assessment (Connectivity, Financial Access, Digital Usage, Digital Safety, and Resilience) across global economies."
        actions={
          <div className="inline-flex rounded-xl border border-sky-200 bg-white p-1 shadow-sm">
            <button
              type="button"
              onClick={() => setAudience("stakeholder")}
              className={`rounded-lg px-3.5 py-1.5 text-xs font-bold transition ${
                audience === "stakeholder"
                  ? "bg-gradient-to-r from-blue-700 to-sky-500 text-white shadow-sm"
                  : "text-slate-600 hover:text-blue-700"
              }`}
            >
              Stakeholder Dashboard
            </button>
            <button
              type="button"
              onClick={() => setAudience("research")}
              className={`rounded-lg px-3.5 py-1.5 text-xs font-bold transition ${
                audience === "research"
                  ? "bg-gradient-to-r from-blue-700 to-sky-500 text-white shadow-sm"
                  : "text-slate-600 hover:text-blue-700"
              }`}
            >
              Research &amp; Model Insights
            </button>
          </div>
        }
      />

      {error && (
        <div className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          <strong>Artifact Notice:</strong> {error}
        </div>
      )}

      {audience === "stakeholder" ? (
        <div className="space-y-6">
          <div className="flex flex-wrap gap-2">
            {STAKEHOLDER_TABS.map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => setSTab(t)}
                className={`rounded-xl px-4 py-2 text-xs font-semibold transition ${
                  sTab === t
                    ? "bg-gradient-to-r from-blue-700 to-sky-500 text-white shadow-sm"
                    : "border border-sky-200 bg-white text-slate-700 hover:bg-sky-50"
                }`}
              >
                {t}
              </button>
            ))}
          </div>

          {sTab === "Overview" && overview && (
            <div className="space-y-6">
              <div className="grid gap-4 sm:grid-cols-3">
                <MetricCard
                  label="Analytical Respondents"
                  value={overview.row_count.toLocaleString()}
                  tone="blue"
                  icon={<Users className="h-4 w-4" />}
                />
                <MetricCard
                  label="Economies Covered"
                  value={overview.economy_count}
                  tone="sky"
                  icon={<Globe className="h-4 w-4" />}
                />
                <MetricCard
                  label="World Bank Regions"
                  value={overview.region_count}
                  tone="blue"
                  icon={<Smartphone className="h-4 w-4" />}
                />
              </div>

              <div className="grid gap-6 lg:grid-cols-2">
                <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm">
                  <h3 className="text-base font-bold text-slate-900 mb-4">
                    Cluster Share Distribution (%)
                  </h3>
                  <div className="h-72">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={overview.cluster_distribution}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                        <YAxis tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Bar dataKey="share" name="Share (%)" fill="#0284c7" radius={[6, 6, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
                  <h3 className="text-base font-bold text-slate-900">
                    Five-Dimension Summary (0–100)
                  </h3>
                  <DataTable rows={overview.dimension_summary || []} />
                </div>
              </div>

              <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
                <h3 className="text-base font-bold text-slate-900">K-Means Cluster Profiles</h3>
                <DataTable rows={overview.cluster_profiles || []} />
              </div>
            </div>
          )}

          {sTab === "Individual Assessment" && (
            <div className="space-y-6">
              <form
                onSubmit={handleAssessIndividual}
                className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-sky-100 pb-4">
                  <div>
                    <h3 className="text-lg font-bold text-slate-900">
                      Individual Inclusion Questionnaire
                    </h3>
                    <p className="text-xs text-slate-500">
                      Enter the 8 Global Findex indicators to compute 5D scores and cluster profile.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={fillExampleInclusion}
                    className="rounded-xl border border-sky-200 bg-sky-50 px-3.5 py-2 text-xs font-semibold text-blue-700 hover:bg-sky-100"
                  >
                    Use Sample Answers
                  </button>
                </div>

                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                  {(schema?.fields || []).map((field: any) => (
                    <div key={field.key}>
                      <label className="block text-xs font-semibold text-slate-700 mb-1">
                        {field.label}
                      </label>
                      <select
                        value={
                          formValues[field.key] === null || formValues[field.key] === undefined
                            ? ""
                            : String(formValues[field.key])
                        }
                        onChange={(e) =>
                          setFormValues((prev) => ({
                            ...prev,
                            [field.key]: e.target.value === "" ? null : Number(e.target.value),
                          }))
                        }
                        className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm"
                      >
                        {field.options.map((opt: any) => (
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

                <div className="flex justify-end">
                  <button
                    type="submit"
                    disabled={indLoading}
                    className="rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-6 py-2.5 text-sm font-bold text-white shadow-sm hover:from-blue-800 hover:to-sky-600 disabled:opacity-60"
                  >
                    {indLoading ? "Profiling..." : "Assess Inclusion Profile"}
                  </button>
                </div>
              </form>

              {indData && (
                <div className="space-y-6">
                  {indData.status !== "success" ? (
                    <div className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
                      <strong>Incomplete Profile:</strong> {indData.message}
                    </div>
                  ) : (
                    <>
                      <div className="grid gap-4 sm:grid-cols-3">
                        <MetricCard
                          label="Assigned Profile"
                          value={indData.profile?.profile_name || "—"}
                          subtext={`Cluster ${indData.profile?.cluster_id}`}
                          tone="blue"
                          icon={<Sparkles className="h-4 w-4" />}
                        />
                        <MetricCard
                          label="Dimensions Available"
                          value={`${Object.keys(indData.dimension_scores || {}).length} / 5`}
                          tone="sky"
                        />
                        <div className="flex items-center justify-end rounded-2xl border border-sky-200 bg-white p-4">
                          <button
                            type="button"
                            onClick={() =>
                              apiDownload(
                                "/api/financial-inclusion/individual/export/pdf",
                                formValues,
                                "financial_inclusion_assessment.pdf"
                              )
                            }
                            className="inline-flex items-center gap-2 rounded-xl bg-blue-700 px-4 py-2.5 text-xs font-bold text-white hover:bg-blue-800"
                          >
                            <FileText className="h-4 w-4" />
                            Download PDF Report
                          </button>
                        </div>
                      </div>

                      <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm">
                        <h4 className="text-base font-bold text-slate-900 mb-3">
                          Five-Dimension Scores
                        </h4>
                        <div className="h-64">
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={dimChartData} layout="vertical" margin={{ left: 100 }}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                              <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} />
                              <YAxis
                                type="category"
                                dataKey="dimension"
                                width={150}
                                tick={{ fontSize: 11 }}
                              />
                              <Tooltip />
                              <Bar dataKey="score" fill="#0284c7" radius={[0, 6, 6, 0]} />
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-emerald-200 bg-emerald-50/70 px-5 py-4 text-xs">
                        <div className="space-y-0.5 text-slate-800">
                          <div className="font-bold text-emerald-800">
                            Step 2 Complete · Inclusion profile saved to Loan Case{" "}
                            <strong>{loanCase.applicantReference}</strong>
                          </div>
                          <p className="text-slate-600">
                            Final step: run Step 3 (Explainable Financial Well-being Assessment) for
                            complete supporting context.
                          </p>
                        </div>
                        <div className="flex flex-wrap gap-2">
                          <Link
                            to="/financial-wellbeing?flow=assessment"
                            className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-4 py-2 font-bold text-white shadow-sm hover:from-blue-800 hover:to-sky-600"
                          >
                            Continue to Step 3: Financial Well-being
                            <ArrowRight className="h-3.5 w-3.5" />
                          </Link>
                          <Link
                            to="/dashboard#decision"
                            className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white px-3.5 py-2 font-semibold text-blue-700 hover:bg-sky-100"
                          >
                            Combined Dossier
                          </Link>
                        </div>
                      </div>

                      {indData.explanation?.suggested_actions?.length > 0 && (
                        <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
                          <h4 className="text-base font-bold text-slate-900">
                            Suggested Follow-up Actions
                          </h4>
                          <DataTable rows={indData.explanation.suggested_actions} />
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}
            </div>
          )}

          {sTab === "Gap Analysis" && (
            <div className="space-y-6">
              <div className="flex flex-wrap gap-4 rounded-2xl border border-sky-100 bg-white p-4 shadow-sm">
                <div>
                  <label className="block text-xs font-bold text-slate-500 mb-1">Scope</label>
                  <select
                    value={gapScope}
                    onChange={(e) => {
                      setGapScope(e.target.value);
                      setGapValue("");
                    }}
                    className="rounded-xl border border-sky-200 bg-sky-50 px-3 py-2 text-sm font-semibold"
                  >
                    <option value="All respondents">All respondents</option>
                    <option value="Economy">Economy</option>
                    <option value="Region">Region</option>
                  </select>
                </div>
                {gapScope === "Economy" && (
                  <div>
                    <label className="block text-xs font-bold text-slate-500 mb-1">Economy</label>
                    <select
                      value={gapValue}
                      onChange={(e) => setGapValue(e.target.value)}
                      className="rounded-xl border border-sky-200 bg-sky-50 px-3 py-2 text-sm"
                    >
                      <option value="">Select economy...</option>
                      {(gaps?.economies || []).map((ec: string) => (
                        <option key={ec} value={ec}>
                          {ec}
                        </option>
                      ))}
                    </select>
                  </div>
                )}
                {gapScope === "Region" && (
                  <div>
                    <label className="block text-xs font-bold text-slate-500 mb-1">Region</label>
                    <select
                      value={gapValue}
                      onChange={(e) => setGapValue(e.target.value)}
                      className="rounded-xl border border-sky-200 bg-sky-50 px-3 py-2 text-sm"
                    >
                      <option value="">Select region...</option>
                      {(gaps?.regions || []).map((rg: string) => (
                        <option key={rg} value={rg}>
                          {rg}
                        </option>
                      ))}
                    </select>
                  </div>
                )}
              </div>

              {gaps && (
                <>
                  <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
                    <h3 className="text-base font-bold text-slate-900">
                      Gap Comparison ({gaps.reference_label} · n={gaps.sample_size?.toLocaleString()})
                    </h3>
                    <DataTable rows={gaps.comparison || []} />
                  </div>
                  <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
                    <h3 className="text-base font-bold text-slate-900">
                      Community Recommendations
                    </h3>
                    <DataTable rows={gaps.recommendations || []} />
                  </div>
                </>
              )}
            </div>
          )}

          {sTab === "Economy Distribution" && distribution && (
            <div className="space-y-6">
              <div className="rounded-2xl border border-sky-100 bg-white p-4 shadow-sm">
                <label className="block text-xs font-bold text-slate-500 mb-1">
                  Inspect Economy
                </label>
                <select
                  value={selectedEconomy}
                  onChange={(e) => setSelectedEconomy(e.target.value)}
                  className="rounded-xl border border-sky-200 bg-sky-50 px-3 py-2 text-sm font-semibold"
                >
                  {(distribution.economies || []).map((ec: string) => (
                    <option key={ec} value={ec}>
                      {ec}
                    </option>
                  ))}
                </select>
              </div>
              <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
                <h3 className="text-base font-bold text-slate-900">
                  Cluster Breakdown — {distribution.selected_economy}
                </h3>
                <DataTable rows={distribution.selected_economy_clusters || []} />
              </div>
              <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
                <h3 className="text-base font-bold text-slate-900">
                  Dominant Cluster by Economy
                </h3>
                <DataTable rows={distribution.dominant_by_economy || []} maxRows={50} />
              </div>
            </div>
          )}

          {sTab === "Regional Subgroups" && subgroups && (
            <div className="space-y-6">
              <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm">
                <h3 className="text-base font-bold text-slate-900 mb-4">
                  Dimension Means Across World Bank Regions
                </h3>
                <div className="h-80">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={subgroups.all_regions_means || []}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="regionwb" tick={{ fontSize: 10 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="score_connectivity" name="Connectivity" fill="#1d4ed8" />
                      <Bar dataKey="score_financial_access" name="Access" fill="#0284c7" />
                      <Bar dataKey="score_digital_financial_usage" name="Usage" fill="#38bdf8" />
                      <Bar dataKey="score_financial_resilience" name="Resilience" fill="#0ea5e9" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <DataTable rows={subgroups.all_regions_means || []} />
            </div>
          )}
        </div>
      ) : (
        <div className="space-y-6">
          <div className="flex flex-wrap gap-2">
            {RESEARCH_TABS.map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => setRTab(t)}
                className={`rounded-xl px-4 py-2 text-xs font-semibold transition ${
                  rTab === t
                    ? "bg-gradient-to-r from-blue-700 to-sky-500 text-white shadow-sm"
                    : "border border-sky-200 bg-white text-slate-700 hover:bg-sky-50"
                }`}
              >
                {t}
              </button>
            ))}
          </div>

          {!research ? (
            <div className="rounded-2xl border border-sky-100 bg-white p-8 text-center text-sm text-slate-500">
              Loading Component 02 research artifacts...
            </div>
          ) : (
            <div className="space-y-6">
              {rTab === "Dataset & Quality" && (
                <>
                  <DataTable rows={research.dataset_quality?.missingness || []} />
                  <DataTable rows={research.dataset_quality?.codebook_register || []} />
                </>
              )}
              {rTab === "Dimension Construction" && (
                <>
                  <DataTable rows={research.dimension_construction?.summary || []} />
                  <DataTable rows={research.dimension_construction?.country_coverage || []} maxRows={40} />
                </>
              )}
              {rTab === "K-Means Profiles" && (
                <pre className="rounded-3xl bg-slate-900 p-6 text-xs text-sky-200 overflow-auto max-h-[500px]">
                  {JSON.stringify(research.clustering, null, 2)}
                </pre>
              )}
              {rTab === "Held-Out Validation" && (
                <>
                  <DataTable rows={research.heldout_validation?.metric_summary || []} />
                  <DataTable rows={research.heldout_validation?.metrics_by_seed || []} />
                </>
              )}
              {rTab === "Supervised Models" && (
                <>
                  <DataTable rows={research.supervised?.baseline_metrics || []} />
                  <DataTable rows={research.supervised?.tuning_metrics || []} />
                </>
              )}
              {rTab === "SHAP Explainability" && (
                <>
                  <DataTable rows={research.shap?.global_importance || []} />
                  <DataTable rows={research.shap?.local_explanations || []} maxRows={40} />
                </>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

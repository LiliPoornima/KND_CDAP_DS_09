import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  ArrowRight,
  CreditCard,
  FileText,
  Globe,
  Landmark,
  ShieldCheck,
  Smartphone,
  Sparkles,
  Wallet,
  Wifi,
  type LucideIcon,
} from "lucide-react";
import { apiDownload, apiGet, apiPost } from "../api/client";
import { useLoanCase } from "../context/LoanCaseContext";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import DataTable from "../components/DataTable";
import AssessmentProgressBar from "../components/AssessmentProgressBar";
import NextStepReminderModal from "../components/NextStepReminderModal";

interface InclusionProfileSummary {
  cluster_id: number;
  respondents: number;
  percent_of_candidate: number;
}

interface InclusionOverview {
  cluster_names: Record<string, string>;
  cluster_profiles: InclusionProfileSummary[];
  economy_count: number;
  profile_descriptions: Record<string, string>;
  row_count: number;
}

interface SchemaOption {
  value: number | null;
  label: string;
}

interface SchemaField {
  key: string;
  label: string;
  dimension: string;
  options: SchemaOption[];
}

interface InclusionSchema {
  fields: SchemaField[];
}

interface AssignedProfile {
  cluster_id: number;
  profile_name: string;
  profile_description?: string;
}

interface DimensionEvidence {
  dimension: string;
  individual_score: number;
  cluster_mean_score: number;
  difference_from_cluster_mean: number;
  observation: string;
}

interface FollowUpAction {
  dimension: string;
  reason: string;
  action: string;
  stakeholder?: string;
  monitor?: string;
}

interface InclusionResult {
  status: string;
  message?: string;
  dimension_scores: Record<string, number | null>;
  profile?: AssignedProfile;
  explanation?: {
    dimension_evidence?: DimensionEvidence[];
    suggested_actions?: FollowUpAction[];
  };
}

interface ShapImportance {
  cluster_id: number;
  feature: string;
  mean_absolute_shap_decision_score: number;
  rank_within_cluster: number;
}

interface AssessmentResponse {
  result: InclusionResult;
  shap_global: ShapImportance[];
}

interface DimensionDefinition {
  key: string;
  title: string;
  description: string;
  icon: LucideIcon;
}

const DIMENSIONS: DimensionDefinition[] = [
  {
    key: "Connectivity",
    title: "Dimension 01 · Connectivity",
    description: "Mobile phone ownership and recent internet use.",
    icon: Wifi,
  },
  {
    key: "Financial Access",
    title: "Dimension 02 · Financial Access",
    description: "Access to a formal financial account.",
    icon: Landmark,
  },
  {
    key: "Digital Financial Usage",
    title: "Dimension 03 · Digital Financial Usage",
    description: "Use of digital financial services and payments.",
    icon: CreditCard,
  },
  {
    key: "Digital Safety",
    title: "Dimension 04 · Digital Safety",
    description: "Phone-protection practices captured by the study.",
    icon: ShieldCheck,
  },
  {
    key: "Financial Resilience",
    title: "Dimension 05 · Financial Resilience",
    description: "Savings and capacity to manage financial shocks.",
    icon: Wallet,
  },
];

const PROFILE_ICONS: LucideIcon[] = [ShieldCheck, Globe, Landmark, Smartphone, CreditCard];
const PROFILE_TONES = [
  "border-rose-200 bg-rose-50 text-rose-700 dark:border-rose-400/20 dark:bg-rose-950/25 dark:text-rose-300",
  "border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-400/20 dark:bg-emerald-950/25 dark:text-emerald-300",
  "border-blue-200 bg-blue-50 text-blue-700 dark:border-blue-400/20 dark:bg-blue-950/25 dark:text-blue-300",
  "border-amber-200 bg-amber-50 text-amber-700 dark:border-amber-400/20 dark:bg-amber-950/25 dark:text-amber-300",
  "border-slate-200 bg-slate-50 text-slate-700 dark:border-slate-400/20 dark:bg-slate-800/50 dark:text-slate-300",
];
const DIMENSION_SCORE_KEYS: Record<string, string> = {
  Connectivity: "score_connectivity",
  "Financial Access": "score_financial_access",
  "Digital Financial Usage": "score_digital_financial_usage",
  "Digital Safety": "score_digital_safety",
  "Financial Resilience": "score_financial_resilience",
};
const FEATURE_LABELS: Record<string, string> = {
  female: "Sex",
  educ: "Education",
  inc_q: "Income group",
  emp_in: "Employment",
  urbanicity: "Urbanicity",
  regionwb: "World Bank region",
  age: "Age",
};

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "The request could not be completed.";
}

export default function FinancialInclusionPage() {
  const [searchParams] = useSearchParams();
  const isAssessmentFlow = searchParams.get("flow") === "assessment";
  const { loanCase, recordFinancialInclusion } = useLoanCase();

  const [overview, setOverview] = useState<InclusionOverview | null>(null);
  const [schema, setSchema] = useState<InclusionSchema | null>(null);
  const [formValues, setFormValues] = useState<Record<string, number | null>>({});
  const [assessment, setAssessment] = useState<AssessmentResponse | null>(null);
  const [loadingPage, setLoadingPage] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [showNextReminder, setShowNextReminder] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([
      apiGet<InclusionOverview>("/api/financial-inclusion/overview"),
      apiGet<InclusionSchema>("/api/financial-inclusion/individual/schema"),
    ])
      .then(([overviewData, schemaData]) => {
        if (!active) return;
        setOverview(overviewData);
        setSchema(schemaData);
        setFormValues(
          schemaData.fields.reduce<Record<string, number | null>>((values, field) => {
            values[field.key] = null;
            return values;
          }, {})
        );
      })
      .catch((requestError: unknown) => {
        if (active) setError(getErrorMessage(requestError));
      })
      .finally(() => {
        if (active) setLoadingPage(false);
      });

    return () => {
      active = false;
    };
  }, []);

  async function handleAssessIndividual(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (isAssessmentFlow && !loanCase.creditRisk) {
      setError(
        "Please complete Step 1 (Applicant Credit Risk Assessment) first before completing Step 2."
      );
      return;
    }

    setSubmitting(true);
    setError(null);
    try {
      const response = await apiPost<AssessmentResponse>(
        "/api/financial-inclusion/individual/assess",
        formValues
      );
      setAssessment(response);
      if (response.result.status === "success" && response.result.profile) {
        recordFinancialInclusion({
          profileName: response.result.profile.profile_name || "Profile Assigned",
          clusterId: response.result.profile.cluster_id,
          dimensionScores: response.result.dimension_scores,
          suggestedActionsCount: response.result.explanation?.suggested_actions?.length || 0,
        });
        if (!loanCase.financialWellbeing) {
          setShowNextReminder(true);
        }
      }
    } catch (requestError: unknown) {
      setError(getErrorMessage(requestError));
    } finally {
      setSubmitting(false);
    }
  }

  function setAnswer(key: string, value: number | null) {
    setFormValues((previous) => ({ ...previous, [key]: value }));
    setAssessment(null);
    setError(null);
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
    setAssessment(null);
    setError(null);
  }

  async function handleDownloadReport() {
    try {
      await apiDownload(
        "/api/financial-inclusion/individual/export/pdf",
        formValues,
        "financial_inclusion_assessment.pdf"
      );
      setError(null);
    } catch (downloadError: unknown) {
      setError(getErrorMessage(downloadError));
    }
  }

  const result = assessment?.result;
  const scoreRows = DIMENSIONS.map((dimension) => {
    const rawScore = result?.dimension_scores?.[DIMENSION_SCORE_KEYS[dimension.key]];
    const score =
      typeof rawScore === "number" && Number.isFinite(rawScore) && rawScore >= 0 && rawScore <= 1
        ? rawScore
        : null;
    return { dimension: dimension.key, score };
  });
  const availableScores = scoreRows.filter(
    (row): row is { dimension: string; score: number } => row.score !== null
  );
  const highestScore =
    availableScores.length > 0 ? Math.max(...availableScores.map((row) => row.score)) : null;
  const lowestScore =
    availableScores.length > 0 ? Math.min(...availableScores.map((row) => row.score)) : null;
  const strongest = availableScores.filter(
    (row) => highestScore !== null && Math.abs(row.score - highestScore) <= 1e-9
  );
  const weakest = availableScores.filter(
    (row) => lowestScore !== null && Math.abs(row.score - lowestScore) <= 1e-9
  );
  const overallScore =
    availableScores.length === DIMENSIONS.length
      ? (availableScores.reduce((total, row) => total + row.score, 0) / DIMENSIONS.length) * 100
      : null;

  const informationNotes = (schema?.fields || []).flatMap((field) => {
    const value = formValues[field.key];
    const nonSubstantive =
      (field.key === "fin24a" && (value === 4 || value === 5)) ||
      (field.key === "fin24b" && (value === 5 || value === 6));
    if (value !== null && !nonSubstantive) return [];
    const label = field.options.find((option) => option.value === value)?.label || "Not available";
    return [`${field.label}: ${label}`];
  });

  const actions = (result?.explanation?.suggested_actions || []).filter((action) =>
    availableScores.some(
      (row) =>
        row.dimension.toLocaleLowerCase() === action.dimension.toLocaleLowerCase()
    )
  );
  const shapRows = (assessment?.shap_global || [])
    .filter((row) => row.cluster_id === result?.profile?.cluster_id)
    .map((row) => ({
      ...row,
      factor: FEATURE_LABELS[row.feature] || row.feature,
    }))
    .sort(
      (left, right) =>
        right.mean_absolute_shap_decision_score - left.mean_absolute_shap_decision_score
    );
  const evidenceRows = (result?.explanation?.dimension_evidence || []).map((item) => ({
    Dimension: item.dimension,
    "Observed score (0 to 1)": item.individual_score,
    "Saved profile mean (0 to 1)": item.cluster_mean_score,
    "Difference from profile mean": item.difference_from_cluster_mean,
    Observation: item.observation,
  }));
  const profiles = [...(overview?.cluster_profiles || [])].sort(
    (left, right) => left.cluster_id - right.cluster_id
  );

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
        eyebrow="Component 02 · Financial Inclusion Decision Support"
        title="Digital Financial Inclusion Assessment"
        subtitle="Understand an individual's inclusion profile, review the five underlying dimensions, and identify areas for further investigation."
      />

      {error && (
        <div
          role="alert"
          className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900 dark:border-amber-400/30 dark:bg-amber-950/30 dark:text-amber-200"
        >
          <strong>Financial inclusion notice:</strong> {error}
        </div>
      )}

      {loadingPage ? (
        <div className="rounded-2xl border border-sky-100 bg-white p-8 text-center text-sm text-slate-500 shadow-sm dark:border-sky-400/20 dark:bg-navy-900 dark:text-slate-300">
          Loading saved profiles and assessment questions...
        </div>
      ) : (
        <>
          <section className="space-y-4">
            <div>
              <h2 className="text-lg font-bold text-slate-900 dark:text-white">
                Five possible financial inclusion profiles
              </h2>
              <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
                Saved profile descriptions provide context; the assessment below assigns a profile
                using the existing model.
              </p>
            </div>
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
              {profiles.map((profile, index) => {
                const Icon = PROFILE_ICONS[index % PROFILE_ICONS.length];
                const id = String(profile.cluster_id);
                const name = overview?.cluster_names[id] || `Saved profile ${id}`;
                const description =
                  overview?.profile_descriptions?.[id] ||
                  "Saved descriptive profile of observed inclusion dimensions.";
                return (
                  <article
                    key={profile.cluster_id}
                    className="rounded-2xl border border-sky-100 bg-white p-4 shadow-sm dark:border-sky-400/20 dark:bg-navy-900"
                  >
                    <div className="flex items-start justify-between gap-3">
                      <span
                        className={`inline-flex h-10 w-10 items-center justify-center rounded-xl border ${PROFILE_TONES[index % PROFILE_TONES.length]}`}
                      >
                        <Icon className="h-5 w-5" />
                      </span>
                      <span className="rounded-full bg-sky-50 px-2.5 py-1 text-[11px] font-semibold text-blue-700 dark:bg-navy-800 dark:text-sky-300">
                        Cluster {profile.cluster_id}
                      </span>
                    </div>
                    <h3 className="mt-3 text-sm font-bold text-slate-900 dark:text-white">
                      {name}
                    </h3>
                    <p className="mt-2 min-h-12 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                      {description}
                    </p>
                    <p className="mt-3 border-t border-sky-100 pt-3 text-xs text-slate-500 dark:border-sky-400/15 dark:text-slate-400">
                      {profile.respondents.toLocaleString()} respondents ·{" "}
                      {profile.percent_of_candidate.toFixed(1)}% of sample
                    </p>
                  </article>
                );
              })}
            </div>
          </section>

          <form
            onSubmit={handleAssessIndividual}
            className="space-y-5 rounded-3xl border border-sky-100 bg-white p-5 shadow-sm sm:p-7 dark:border-sky-400/20 dark:bg-navy-900"
          >
            <div className="flex flex-wrap items-start justify-between gap-3 border-b border-sky-100 pb-4 dark:border-sky-400/15">
              <div>
                <h2 className="text-lg font-bold text-slate-900 dark:text-white">
                  Customer Information
                </h2>
                <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
                  Enter the respondent's known information to calculate five dimension scores and a
                  saved profile.
                </p>
              </div>
              <button
                type="button"
                onClick={fillExampleInclusion}
                className="rounded-xl border border-sky-200 bg-sky-50 px-3.5 py-2 text-xs font-semibold text-blue-700 transition hover:bg-sky-100 dark:border-sky-400/25 dark:bg-navy-800 dark:text-sky-200 dark:hover:bg-navy-700"
              >
                Use Sample Answers
              </button>
            </div>

            <div className="grid gap-4 lg:grid-cols-2">
              {DIMENSIONS.map((dimension) => {
                const Icon = dimension.icon;
                const fields = (schema?.fields || []).filter(
                  (field) => field.dimension === dimension.key
                );
                return (
                  <section
                    key={dimension.key}
                    className="rounded-2xl border border-sky-100 bg-sky-50/40 p-4 dark:border-sky-400/15 dark:bg-navy-950/50"
                  >
                    <div className="mb-4 flex items-start gap-3">
                      <span className="mt-0.5 rounded-lg bg-white p-2 text-blue-700 shadow-sm dark:bg-navy-800 dark:text-sky-300">
                        <Icon className="h-4 w-4" />
                      </span>
                      <div>
                        <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                          {dimension.title}
                        </h3>
                        <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
                          {dimension.description}
                        </p>
                      </div>
                    </div>
                    <div className="space-y-3">
                      {fields.map((field) => (
                        <div key={field.key}>
                          <label
                            htmlFor={`inclusion-${field.key}`}
                            className="mb-1.5 block text-xs font-semibold text-slate-700 dark:text-slate-200"
                          >
                            {field.label}
                          </label>
                          <select
                            id={`inclusion-${field.key}`}
                            value={
                              formValues[field.key] === null ||
                              formValues[field.key] === undefined
                                ? ""
                                : String(formValues[field.key])
                            }
                            onChange={(event) =>
                              setAnswer(
                                field.key,
                                event.target.value === "" ? null : Number(event.target.value)
                              )
                            }
                            className="w-full rounded-xl border border-sky-200 bg-white px-3 py-2.5 text-sm text-slate-800 outline-none transition focus:border-blue-500 focus:ring-2 focus:ring-blue-500/15 dark:border-sky-400/20 dark:bg-navy-900 dark:text-slate-100"
                          >
                            {field.options.map((option, optionIndex) => (
                              <option
                                key={`${field.key}-${optionIndex}`}
                                value={option.value === null ? "" : String(option.value)}
                              >
                                {option.label}
                              </option>
                            ))}
                          </select>
                        </div>
                      ))}
                    </div>
                  </section>
                );
              })}
            </div>

            <div className="flex flex-col gap-3 rounded-2xl border border-blue-100 bg-blue-50/60 p-4 text-xs leading-relaxed text-blue-900 sm:flex-row sm:items-start dark:border-blue-400/20 dark:bg-blue-950/25 dark:text-blue-200">
              <Sparkles className="mt-0.5 h-4 w-4 shrink-0" />
              <p>
                Choose “Not available” when information is unknown or was not collected. Do not
                substitute “No” for missing information. “Don't know” and “Prefer not to answer”
                remain separate responses where available.
              </p>
            </div>

            <div className="flex justify-end">
              <button
                type="submit"
                disabled={submitting || loadingPage || !schema}
                className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-5 py-2.5 text-sm font-bold text-white shadow-sm transition hover:from-blue-800 hover:to-sky-600 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {submitting ? "Generating assessment..." : "Generate Financial Inclusion Assessment"}
                <ArrowRight className="h-4 w-4" />
              </button>
            </div>
          </form>

          {result && (
            <section className="space-y-5" aria-live="polite">
              <div className="flex flex-wrap items-end justify-between gap-3">
                <div>
                  <h2 className="text-xl font-bold text-slate-900 dark:text-white">
                    Assessment Results
                  </h2>
                  <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
                    Descriptive findings from the submitted answers and saved profile model.
                  </p>
                </div>
                {result.status === "success" && result.profile && (
                  <button
                    type="button"
                    onClick={handleDownloadReport}
                    className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-4 py-2.5 text-xs font-semibold text-blue-700 shadow-sm transition hover:bg-sky-50 dark:border-sky-400/25 dark:bg-navy-900 dark:text-sky-200 dark:hover:bg-navy-800"
                  >
                    <FileText className="h-4 w-4" />
                    Download PDF Report
                  </button>
                )}
              </div>

              {result.status !== "success" || !result.profile ? (
                <div
                  role="status"
                  className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900 dark:border-amber-400/30 dark:bg-amber-950/30 dark:text-amber-200"
                >
                  <strong>Assessment incomplete:</strong>{" "}
                  {result.message ||
                    "A saved profile was not assigned because required dimension information is unavailable."}
                </div>
              ) : (
                <div className="grid gap-4 sm:grid-cols-[minmax(0,1fr)_auto]">
                  <div className="rounded-2xl border border-sky-100 bg-white p-5 shadow-sm dark:border-sky-400/20 dark:bg-navy-900">
                    <div className="flex items-start gap-3">
                      <span className="rounded-xl bg-blue-50 p-2.5 text-blue-700 dark:bg-navy-800 dark:text-sky-300">
                        <Sparkles className="h-5 w-5" />
                      </span>
                      <div>
                        <p className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                          Assigned profile
                        </p>
                        <h3 className="mt-1 text-lg font-bold text-slate-900 dark:text-white">
                          {result.profile.profile_name}
                        </h3>
                        {result.profile.profile_description && (
                          <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
                            {result.profile.profile_description}
                          </p>
                        )}
                      </div>
                    </div>
                    <p className="mt-4 border-t border-sky-100 pt-3 text-xs text-slate-500 dark:border-sky-400/15 dark:text-slate-400">
                      Descriptive financial inclusion assessment; not a creditworthiness,
                      default-risk, loan eligibility, causal, or automated policy decision.
                    </p>
                  </div>
                  <MetricCard
                    label="Cluster identifier"
                    value={result.profile.cluster_id}
                    subtext={`${availableScores.length} of 5 dimension scores available`}
                    tone="sky"
                    icon={<Sparkles className="h-4 w-4" />}
                  />
                </div>
              )}

              {availableScores.length > 0 && (
                <>
                  <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                    {overallScore !== null && (
                      <MetricCard
                        label="Mean dimension score"
                        value={`${overallScore.toFixed(1)} / 100`}
                        subtext="Display-only mean of five available 0–1 scores"
                        tone="blue"
                      />
                    )}
                    <MetricCard
                      label="Strongest dimension"
                      value={strongest.map((row) => row.dimension).join(", ")}
                      subtext={
                        highestScore === null ? undefined : `Observed score ${highestScore.toFixed(2)} / 1`
                      }
                      tone="emerald"
                    />
                    <MetricCard
                      label="Priority for follow-up"
                      value={weakest.map((row) => row.dimension).join(", ")}
                      subtext={
                        lowestScore === null ? undefined : `Observed score ${lowestScore.toFixed(2)} / 1`
                      }
                      tone="amber"
                    />
                    {informationNotes.length > 0 && (
                      <MetricCard
                        label="Information completeness"
                        value={`${informationNotes.length} input${informationNotes.length === 1 ? "" : "s"}`}
                        subtext="Unavailable or non-substantive responses"
                        tone="sky"
                      />
                    )}
                  </div>

                  <div className="grid gap-5 lg:grid-cols-[minmax(0,1.3fr)_minmax(18rem,0.7fr)]">
                    <div className="rounded-3xl border border-sky-100 bg-white p-5 shadow-sm sm:p-6 dark:border-sky-400/20 dark:bg-navy-900">
                      <h3 className="text-base font-bold text-slate-900 dark:text-white">
                        Five-dimension score summary
                      </h3>
                      <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                        Scores range from 0 to 1. Unavailable dimensions are omitted, not treated
                        as zero.
                      </p>
                      <div className="mt-4 h-72">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart
                            data={[...availableScores].sort((left, right) => left.score - right.score)}
                            layout="vertical"
                            margin={{ left: 18, right: 24, top: 8, bottom: 8 }}
                          >
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                            <XAxis
                              type="number"
                              domain={[0, 1]}
                              tick={{ fontSize: 11, fill: "#64748b" }}
                            />
                            <YAxis
                              type="category"
                              dataKey="dimension"
                              width={150}
                              tick={{ fontSize: 11, fill: "#64748b" }}
                            />
                            <Tooltip
                              formatter={(value) => [Number(value).toFixed(3), "Dimension score"]}
                            />
                            <Bar dataKey="score" radius={[0, 6, 6, 0]}>
                              {[...availableScores]
                                .sort((left, right) => left.score - right.score)
                                .map((row) => {
                                  const isHighest =
                                    highestScore !== null &&
                                    Math.abs(row.score - highestScore) <= 1e-9;
                                  const isLowest =
                                    lowestScore !== null &&
                                    Math.abs(row.score - lowestScore) <= 1e-9;
                                  return (
                                    <Cell
                                      key={row.dimension}
                                      fill={
                                        isHighest && isLowest
                                          ? "#8b5cf6"
                                          : isHighest
                                            ? "#0d9488"
                                            : isLowest
                                              ? "#f59e0b"
                                              : "#0284c7"
                                      }
                                    />
                                  );
                                })}
                            </Bar>
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                      {overallScore !== null && (
                        <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
                          The mean is a display summary, not a validated index or probability.
                        </p>
                      )}
                    </div>

                    <div className="space-y-4">
                      {informationNotes.length > 0 && (
                        <details className="rounded-2xl border border-sky-100 bg-white p-5 shadow-sm dark:border-sky-400/20 dark:bg-navy-900">
                          <summary className="cursor-pointer text-sm font-bold text-slate-900 dark:text-white">
                            Review information notes
                          </summary>
                          <ul className="mt-3 list-disc space-y-1 pl-5 text-xs text-slate-600 dark:text-slate-300">
                            {informationNotes.map((note) => (
                              <li key={note}>{note}</li>
                            ))}
                          </ul>
                          <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">
                            Unavailable and non-substantive responses are not interpreted as “No”.
                          </p>
                        </details>
                      )}
                      {actions.length > 0 && (
                        <div className="rounded-2xl border border-sky-100 bg-white p-5 shadow-sm dark:border-sky-400/20 dark:bg-navy-900">
                          <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                            Recommended areas for follow-up
                          </h3>
                          <div className="mt-3 space-y-3">
                            {actions.map((action) => {
                              const score = availableScores.find(
                                (row) =>
                                  row.dimension.toLocaleLowerCase() ===
                                  action.dimension.toLocaleLowerCase()
                              )?.score;
                              return (
                                <article
                                  key={action.dimension}
                                  className="rounded-xl border border-sky-100 bg-sky-50/50 p-3 dark:border-sky-400/15 dark:bg-navy-950/50"
                                >
                                  <div className="flex items-center justify-between gap-2">
                                    <h4 className="text-xs font-bold text-blue-800 dark:text-sky-200">
                                      {action.dimension}
                                    </h4>
                                    {score !== undefined && (
                                      <span className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">
                                        {score.toFixed(2)} / 1
                                      </span>
                                    )}
                                  </div>
                                  <p className="mt-2 text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                                    {action.action}
                                  </p>
                                  <p className="mt-2 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                                    {action.reason}
                                  </p>
                                  {action.stakeholder && (
                                    <p className="mt-2 text-[11px] text-slate-500 dark:text-slate-400">
                                      Potential stakeholders: {action.stakeholder}
                                    </p>
                                  )}
                                  {action.monitor && (
                                    <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                                      Possible monitoring indicator: {action.monitor}
                                    </p>
                                  )}
                                </article>
                              );
                            })}
                          </div>
                          <p className="mt-3 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                            These are prompts for stakeholder investigation, not proven or
                            guaranteed interventions.
                          </p>
                        </div>
                      )}
                    </div>
                  </div>
                </>
              )}

              {availableScores.length === 0 && informationNotes.length > 0 && (
                <div className="rounded-2xl border border-amber-200 bg-amber-50 p-5 dark:border-amber-400/25 dark:bg-amber-950/25">
                  <h3 className="text-sm font-bold text-amber-900 dark:text-amber-200">
                    Information completeness
                  </h3>
                  <p className="mt-1 text-xs text-amber-800 dark:text-amber-300">
                    No dimension scores could be calculated from the available substantive inputs.
                  </p>
                  <ul className="mt-3 list-disc space-y-1 pl-5 text-xs text-amber-900 dark:text-amber-200">
                    {informationNotes.map((note) => (
                      <li key={note}>{note}</li>
                    ))}
                  </ul>
                </div>
              )}

              {evidenceRows.length > 0 && (
                <div className="space-y-3 rounded-3xl border border-sky-100 bg-white p-5 shadow-sm sm:p-6 dark:border-sky-400/20 dark:bg-navy-900">
                  <div>
                    <h3 className="text-base font-bold text-slate-900 dark:text-white">
                      Individual profile assignment evidence
                    </h3>
                    <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                      Observed scores and differences from the saved profile mean describe the
                      K-Means assignment; they are not SHAP values.
                    </p>
                  </div>
                  <DataTable
                    rows={evidenceRows}
                    columns={[
                      "Dimension",
                      "Observed score (0 to 1)",
                      "Saved profile mean (0 to 1)",
                      "Difference from profile mean",
                      "Observation",
                    ]}
                  />
                </div>
              )}

              {result.profile && (
                <div className="space-y-4 rounded-3xl border border-sky-100 bg-white p-5 shadow-sm sm:p-6 dark:border-sky-400/20 dark:bg-navy-900">
                  <div>
                    <h3 className="text-base font-bold text-slate-900 dark:text-white">
                      Explainable insights
                    </h3>
                    <p className="mt-1 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                      Global SHAP values describe a separate supervised model that predicts saved
                      profile labels. They do not explain this individual's K-Means assignment.
                    </p>
                  </div>
                  {shapRows.length > 0 ? (
                    <div className="h-72">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={shapRows}
                          layout="vertical"
                          margin={{ left: 12, right: 24, top: 8, bottom: 8 }}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                          <XAxis
                            type="number"
                            tick={{ fontSize: 11, fill: "#64748b" }}
                          />
                          <YAxis
                            type="category"
                            dataKey="factor"
                            width={120}
                            tick={{ fontSize: 11, fill: "#64748b" }}
                          />
                          <Tooltip
                            formatter={(value) => [
                              Number(value).toFixed(4),
                              "Mean absolute contribution",
                            ]}
                          />
                          <Bar
                            dataKey="mean_absolute_shap_decision_score"
                            name="Mean absolute SHAP contribution"
                            fill="#2563eb"
                            radius={[0, 6, 6, 0]}
                          />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <p className="rounded-xl bg-sky-50 p-4 text-sm text-slate-600 dark:bg-navy-950 dark:text-slate-300">
                      Saved global SHAP values for this profile are unavailable.
                    </p>
                  )}
                  <p className="text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                    SHAP values show contribution magnitude only in this summary. Individual SHAP
                    explanations are not available; these values are not causes, creditworthiness,
                    or loan eligibility.
                  </p>
                </div>
              )}

              {isAssessmentFlow && result.status === "success" && (
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-emerald-200 bg-emerald-50/70 px-5 py-4 text-xs dark:border-emerald-400/25 dark:bg-emerald-950/25">
                  <div className="space-y-1">
                    <p className="font-bold text-emerald-800 dark:text-emerald-300">
                      Step 2 Complete · Inclusion profile recorded for{" "}
                      <strong>{loanCase.applicantReference}</strong>
                    </p>
                    <p className="text-slate-600 dark:text-slate-300">
                      Continue to the final supporting assessment before reviewing the loan case.
                    </p>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <Link
                      to="/financial-wellbeing?flow=assessment"
                      className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-4 py-2 font-bold text-white shadow-sm hover:from-blue-800 hover:to-sky-600"
                    >
                      Continue to Step 3
                      <ArrowRight className="h-3.5 w-3.5" />
                    </Link>
                    <Link
                      to="/dashboard#decision"
                      className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white px-3.5 py-2 font-semibold text-blue-700 hover:bg-sky-100 dark:border-sky-400/25 dark:bg-navy-900 dark:text-sky-200 dark:hover:bg-navy-800"
                    >
                      Combined Dossier
                    </Link>
                  </div>
                </div>
              )}
            </section>
          )}
        </>
      )}
    </div>
  );
}

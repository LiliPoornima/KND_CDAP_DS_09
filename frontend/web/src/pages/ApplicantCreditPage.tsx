import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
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
  CheckCircle2,
  Download,
  FileText,
  Sliders,
  Sparkles,
  XCircle,
} from "lucide-react";
import { apiDownload, apiGet, apiPost } from "../api/client";
import { useLoanCase } from "../context/LoanCaseContext";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import DataTable from "../components/DataTable";
import AssessmentProgressBar from "../components/AssessmentProgressBar";
import NextStepReminderModal from "../components/NextStepReminderModal";

interface SchemaOptions {
  options: Record<string, string[]>;
}

interface FormState {
  applicant_reference: string;
  income: string;
  requested_credit: string;
  annuity: string;
  children: string;
  household: string;
  years_employed: string;
  contract: string;
  income_type: string;
  education: string;
  family: string;
  housing: string;
  occupation: string;
  car: string;
  property_owner: string;
  additional_information_provided: boolean;
  monthly_debt: string;
  outstanding_balance: string;
  missed_payments: string;
  credit_history: string;
  credit_utilisation: string;
}

const INITIAL_FORM: FormState = {
  applicant_reference: "",
  income: "",
  requested_credit: "",
  annuity: "",
  children: "0",
  household: "1",
  years_employed: "",
  contract: "",
  income_type: "",
  education: "",
  family: "",
  housing: "",
  occupation: "",
  car: "",
  property_owner: "",
  additional_information_provided: false,
  monthly_debt: "",
  outstanding_balance: "",
  missed_payments: "",
  credit_history: "",
  credit_utilisation: "",
};

export default function ApplicantCreditPage() {
  const { loanCase, recordCreditRisk } = useLoanCase();
  const [schema, setSchema] = useState<SchemaOptions["options"] | null>(null);
  const [form, setForm] = useState<FormState>(() => ({
    ...INITIAL_FORM,
    applicant_reference: loanCase.applicantReference || "",
  }));
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<any | null>(null);
  const [showNextReminder, setShowNextReminder] = useState(false);

  // Simulator state
  const [simCredit, setSimCredit] = useState<number>(0);
  const [simAnnuity, setSimAnnuity] = useState<number>(0);
  const [simIncome, setSimIncome] = useState<number>(0);
  const [simProperty, setSimProperty] = useState<string>("No");
  const [simResult, setSimResult] = useState<any | null>(null);
  const [simLoading, setSimLoading] = useState(false);

  useEffect(() => {
    apiGet<SchemaOptions>("/api/credit-risk/applicant/schema")
      .then((d) => setSchema(d.options))
      .catch((e) => setError(e.message));
  }, []);

  function updateField<K extends keyof FormState>(key: K, val: FormState[K]) {
    setForm((prev) => ({ ...prev, [key]: val }));
  }

  function fillSampleApplicant() {
    setForm({
      applicant_reference: "APP-2026-0418",
      income: "180000",
      requested_credit: "450000",
      annuity: "24000",
      children: "1",
      household: "3",
      years_employed: "4",
      contract: "Cash loans",
      income_type: "Working",
      education: "Higher education",
      family: "Married",
      housing: "House / apartment",
      occupation: "Core staff",
      car: "Yes",
      property_owner: "Yes",
      additional_information_provided: false,
      monthly_debt: "",
      outstanding_balance: "",
      missed_payments: "",
      credit_history: "",
      credit_utilisation: "",
    });
    setError(null);
  }

  function buildPayload(customForm: FormState = form) {
    return {
      applicant_reference: customForm.applicant_reference || "Applicant",
      income: Number(customForm.income),
      requested_credit: Number(customForm.requested_credit),
      annuity: Number(customForm.annuity),
      children: Number(customForm.children),
      household: Number(customForm.household),
      years_employed: Number(customForm.years_employed),
      contract: customForm.contract,
      income_type: customForm.income_type,
      education: customForm.education,
      family: customForm.family,
      housing: customForm.housing,
      occupation: customForm.occupation,
      car: customForm.car,
      property_owner: customForm.property_owner,
      additional_information_provided: customForm.additional_information_provided,
      monthly_debt: customForm.monthly_debt ? Number(customForm.monthly_debt) : null,
      outstanding_balance: customForm.outstanding_balance
        ? Number(customForm.outstanding_balance)
        : null,
      missed_payments: customForm.missed_payments ? Number(customForm.missed_payments) : null,
      credit_history: customForm.credit_history || null,
      credit_utilisation: customForm.credit_utilisation
        ? Number(customForm.credit_utilisation)
        : null,
    };
  }

  async function handleAssess(e: React.FormEvent) {
    e.preventDefault();
    setError(null);

    const requiredNums = [
      ["Annual income", form.income],
      ["Requested loan amount", form.requested_credit],
      ["Estimated annual installment", form.annuity],
      ["Children", form.children],
      ["Household size", form.household],
      ["Years employed", form.years_employed],
    ];
    for (const [label, val] of requiredNums) {
      if (val === "" || Number.isNaN(Number(val))) {
        setError(`Please enter a valid number for ${label}.`);
        return;
      }
    }
    const requiredSelects = [
      ["Loan type", form.contract],
      ["Income source", form.income_type],
      ["Education level", form.education],
      ["Family status", form.family],
      ["Housing type", form.housing],
      ["Occupation", form.occupation],
      ["Car ownership", form.car],
      ["Property ownership", form.property_owner],
    ];
    for (const [label, val] of requiredSelects) {
      if (!val) {
        setError(`Please select an option for ${label}.`);
        return;
      }
    }

    setLoading(true);
    try {
      const data = await apiPost<any>("/api/credit-risk/applicant/assess", buildPayload());
      setResult(data);
      recordCreditRisk(
        {
          probability: data.probability,
          threshold: data.threshold,
          recommendation: data.recommendation,
          riskCategory: data.risk_category,
          requestedCredit: Number(form.requested_credit),
          income: Number(form.income),
          annuity: Number(form.annuity),
          affordabilityConcerns: data.affordability?.concerns || [],
        },
        form.applicant_reference || loanCase.applicantReference
      );
      setSimCredit(Number(form.requested_credit));
      setSimAnnuity(Number(form.annuity));
      setSimIncome(Number(form.income));
      setSimProperty(form.property_owner);
      setSimResult(null);
      if (!loanCase.financialInclusion || !loanCase.financialWellbeing) {
        setShowNextReminder(true);
      }
    } catch (err: any) {
      setError(err.message || "Assessment failed.");
    } finally {
      setLoading(false);
    }
  }

  async function handleSimulate() {
    setSimLoading(true);
    try {
      const data = await apiPost<any>("/api/credit-risk/applicant/simulate", {
        ...buildPayload(),
        sim_credit: simCredit,
        sim_annuity: simAnnuity,
        sim_income: simIncome,
        sim_property: simProperty,
      });
      setSimResult(data);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setSimLoading(false);
    }
  }

  // Mirrors _apply_counterfactual_target() from the original Streamlit page.
  function applyCounterfactual(cf: Record<string, any>) {
    const updated = { ...form };
    const target = Number(cf.suggested_value);
    if (cf.feature_name === "AMT_ANNUITY") {
      updated.annuity = String(target);
    } else if (cf.feature_name === "AMT_CREDIT") {
      const currentCredit = Number(form.requested_credit);
      updated.requested_credit = String(target);
      if (currentCredit > 0) {
        updated.annuity = String(
          Math.round((Number(form.annuity) * (target / currentCredit)) / 100) * 100
        );
      }
    } else if (cf.feature_name === "AMT_INCOME_TOTAL") {
      updated.income = String(target);
    }
    setForm(updated);
  }

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      <NextStepReminderModal
        open={showNextReminder}
        onClose={() => setShowNextReminder(false)}
        title="Credit Risk Recorded — Next Support Steps"
        description={`Step 1 (Primary Loan Approval Driver) is complete for ${
          result?.applicant_reference || loanCase.applicantReference
        }. Next, complete the 2 additional supporting assessments to enrich your final lending review:`}
        upcomingSteps={[
          {
            label: "Step 2 (Next)",
            title: "Financial Inclusion Profiling & Gap Analytics",
            note: "Additional support: 5-dimension access, digital usage, and resilience profile.",
          },
          {
            label: "Step 3",
            title: "Explainable Financial Well-being Assessment",
            note: "Additional support: savings habits, capability gaps, and interview questions.",
          },
        ]}
        primaryLabel={
          !loanCase.financialInclusion
            ? "Move to Step 2: Financial Inclusion"
            : "Move to Step 3: Financial Well-being"
        }
        primaryTo={
          !loanCase.financialInclusion
            ? "/financial-inclusion?flow=assessment"
            : "/financial-wellbeing?flow=assessment"
        }
      />
      <AssessmentProgressBar currentStep={1} />
      <PageHeader
        eyebrow="Step 1 of 3 · Component 01 · Primary Loan Approval Driver"
        title="Applicant Credit Risk Assessment"
        subtitle="Evaluate payment-difficulty probability, affordability ratios, SHAP feature drivers, counterfactual recourse, and what-if loan terms for bank officer review."
        actions={
          <button
            type="button"
            onClick={fillSampleApplicant}
            className="rounded-xl border border-sky-200 bg-white px-4 py-2 text-xs font-semibold text-blue-700 shadow-sm transition hover:bg-sky-50"
          >
            Load Sample Applicant
          </button>
        }
      />

      {error && (
        <div className="flex items-start gap-2.5 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      )}

      {/* APPLICATION FORM */}
      <form
        onSubmit={handleAssess}
        className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm sm:p-8 space-y-6"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-sky-100 pb-4">
          <div>
            <h2 className="text-lg font-bold text-slate-900">Applicant &amp; Loan Details</h2>
            <p className="text-xs text-slate-500">
              Complete all core fields below to run first-line Home Credit screening.
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              setForm(INITIAL_FORM);
              setResult(null);
              setError(null);
            }}
            className="text-xs font-semibold text-blue-600 hover:underline"
          >
            Reset Form
          </button>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Applicant Reference
            </label>
            <input
              type="text"
              value={form.applicant_reference}
              onChange={(e) => updateField("applicant_reference", e.target.value)}
              placeholder="e.g. APP-2026-001"
              className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Annual Income *
            </label>
            <input
              type="number"
              min="0"
              step="1000"
              value={form.income}
              onChange={(e) => updateField("income", e.target.value)}
              className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Requested Loan Amount *
            </label>
            <input
              type="number"
              min="0"
              step="1000"
              value={form.requested_credit}
              onChange={(e) => updateField("requested_credit", e.target.value)}
              className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Estimated Annual Installment *
            </label>
            <input
              type="number"
              min="0"
              step="500"
              value={form.annuity}
              onChange={(e) => updateField("annuity", e.target.value)}
              className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">Children *</label>
            <input
              type="number"
              min="0"
              step="1"
              value={form.children}
              onChange={(e) => updateField("children", e.target.value)}
              className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Household Size *
            </label>
            <input
              type="number"
              min="1"
              step="1"
              value={form.household}
              onChange={(e) => updateField("household", e.target.value)}
              className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Years Employed *
            </label>
            <input
              type="number"
              min="0"
              step="0.5"
              value={form.years_employed}
              onChange={(e) => updateField("years_employed", e.target.value)}
              className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
            />
          </div>

          {schema && (
            <>
              {(
                [
                  ["contract", "Loan Type *"],
                  ["income_type", "Income Source *"],
                  ["education", "Education Level *"],
                  ["family", "Family Status *"],
                  ["housing", "Housing Type *"],
                  ["occupation", "Occupation *"],
                  ["car", "Car Ownership *", "yes_no"],
                  ["property_owner", "Property Ownership *", "yes_no"],
                ] as const
              ).map(([fieldKey, label, optKey]) => {
                const opts = schema[optKey || fieldKey] || [];
                return (
                  <div key={fieldKey}>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">
                      {label}
                    </label>
                    <select
                      value={form[fieldKey]}
                      onChange={(e) => updateField(fieldKey, e.target.value)}
                      className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                    >
                      <option value="">Select...</option>
                      {opts.map((o) => (
                        <option key={o} value={o}>
                          {o}
                        </option>
                      ))}
                    </select>
                  </div>
                );
              })}
            </>
          )}
        </div>

        <div className="rounded-2xl border border-sky-100 bg-sky-50/50 p-4">
          <label className="flex items-center gap-2.5 text-sm font-semibold text-slate-800 cursor-pointer">
            <input
              type="checkbox"
              checked={form.additional_information_provided}
              onChange={(e) => updateField("additional_information_provided", e.target.checked)}
              className="h-4 w-4 rounded border-sky-300 text-blue-600"
            />
            Include existing debts, repayments, and bureau history disclosures
          </label>
          {form.additional_information_provided && (
            <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Monthly Debt
                </label>
                <input
                  type="number"
                  min="0"
                  value={form.monthly_debt}
                  onChange={(e) => updateField("monthly_debt", e.target.value)}
                  className="w-full rounded-xl border border-sky-200 bg-white px-3 py-2 text-sm"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Outstanding Balance
                </label>
                <input
                  type="number"
                  min="0"
                  value={form.outstanding_balance}
                  onChange={(e) => updateField("outstanding_balance", e.target.value)}
                  className="w-full rounded-xl border border-sky-200 bg-white px-3 py-2 text-sm"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Missed Payments
                </label>
                <input
                  type="number"
                  min="0"
                  value={form.missed_payments}
                  onChange={(e) => updateField("missed_payments", e.target.value)}
                  className="w-full rounded-xl border border-sky-200 bg-white px-3 py-2 text-sm"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Credit History
                </label>
                <select
                  value={form.credit_history}
                  onChange={(e) => updateField("credit_history", e.target.value)}
                  className="w-full rounded-xl border border-sky-200 bg-white px-3 py-2 text-sm"
                >
                  <option value="">Select...</option>
                  {(schema?.credit_history || []).map((o) => (
                    <option key={o} value={o}>
                      {o}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Credit Utilisation (%)
                </label>
                <input
                  type="number"
                  min="0"
                  max="100"
                  value={form.credit_utilisation}
                  onChange={(e) => updateField("credit_utilisation", e.target.value)}
                  className="w-full rounded-xl border border-sky-200 bg-white px-3 py-2 text-sm"
                />
              </div>
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-end gap-3">
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-6 py-3 text-sm font-bold text-white shadow-md shadow-blue-600/25 transition hover:from-blue-800 hover:to-sky-600 disabled:opacity-60"
          >
            {loading ? "Running Assessment..." : "Run Credit Assessment"}
          </button>
        </div>
      </form>

      {/* RESULTS */}
      {result && (
        <div className="space-y-6">
          {result.warnings?.length > 0 && (
            <div className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900 space-y-1">
              <div className="flex items-center gap-2 font-bold">
                <AlertTriangle className="h-4 w-4 text-amber-600" />
                Affordability &amp; Benchmark Range Notices
              </div>
              {result.warnings.map((w: string, i: number) => (
                <p key={i}>• {w}</p>
              ))}
            </div>
          )}

          {/* KPI Strip */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <MetricCard label="Applicant" value={result.applicant_reference} tone="blue" />
            <MetricCard
              label="Default Risk (PD)"
              value={`${(result.probability * 100).toFixed(1)}%`}
              tone={result.recommendation === "YES" ? "emerald" : "rose"}
            />
            <MetricCard
              label="Risk Category"
              value={result.risk_category}
              tone={
                result.risk_category === "Low Risk"
                  ? "emerald"
                  : result.risk_category === "Moderate Risk"
                  ? "amber"
                  : "rose"
              }
            />
            <MetricCard
              label="Model Cutoff"
              value={`${(result.threshold * 100).toFixed(1)}%`}
              tone="sky"
            />
            <MetricCard
              label="Recommendation"
              value={result.recommendation}
              tone={result.recommendation === "YES" ? "emerald" : "rose"}
            />
          </div>

          <div
            className={`flex items-start gap-3 rounded-2xl border p-5 ${
              result.recommendation === "YES"
                ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                : "border-rose-200 bg-rose-50 text-rose-900"
            }`}
          >
            {result.recommendation === "YES" ? (
              <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600" />
            ) : (
              <XCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
            )}
            <div>
              <p className="text-sm font-bold">
                First-Line Screening: {result.recommendation === "YES" ? "Recommended" : "Not Recommended"}
              </p>
              <p className="mt-1 text-sm">{result.recommendation_text}</p>
            </div>
          </div>

          {/* Connected Loan Case Workflow Banner */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-emerald-200 bg-emerald-50/70 px-5 py-4 text-xs">
            <div className="space-y-0.5 text-slate-800">
              <div className="font-bold text-emerald-800">
                Step 1 Complete · Primary Credit Risk saved to Loan Case{" "}
                <strong>{result.applicant_reference}</strong>
              </div>
              <p className="text-slate-600">
                Next: run Step 2 (Financial Inclusion Profiling &amp; Gap Analytics) and Step 3
                (Financial Well-being) for additional lending support.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <Link
                to="/financial-inclusion?flow=assessment"
                className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-4 py-2 font-bold text-white shadow-sm hover:from-blue-800 hover:to-sky-600"
              >
                Continue to Step 2: Financial Inclusion
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
              <Link
                to="/dashboard#decision"
                className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white px-3.5 py-2 font-semibold text-blue-700 hover:bg-sky-100"
              >
                View Dossier
              </Link>
            </div>
          </div>

          {/* Affordability & SHAP Grid */}
          <div className="grid gap-6 lg:grid-cols-12">
            <div className="lg:col-span-5 rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
              <h3 className="text-base font-bold text-slate-900">Financial Affordability Analysis</h3>
              <div className="grid grid-cols-2 gap-3 text-sm">
                <div className="rounded-xl bg-sky-50/70 p-3">
                  <div className="text-xs text-slate-500">Monthly Income</div>
                  <div className="font-bold text-slate-900">
                    {result.affordability.monthly_income.toLocaleString()}
                  </div>
                </div>
                <div className="rounded-xl bg-sky-50/70 p-3">
                  <div className="text-xs text-slate-500">Monthly Installment</div>
                  <div className="font-bold text-slate-900">
                    {result.affordability.monthly_installment.toLocaleString()}
                  </div>
                </div>
                <div className="rounded-xl bg-sky-50/70 p-3">
                  <div className="text-xs text-slate-500">Loan-to-Income</div>
                  <div className="font-bold text-slate-900">
                    {result.affordability.loan_to_income_ratio.toFixed(2)}x
                  </div>
                </div>
                <div className="rounded-xl bg-sky-50/70 p-3">
                  <div className="text-xs text-slate-500">Installment Share</div>
                  <div className="font-bold text-slate-900">
                    {(result.affordability.monthly_installment_share * 100).toFixed(1)}%
                  </div>
                </div>
              </div>
              {result.affordability.concerns?.length > 0 && (
                <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 space-y-1">
                  {result.affordability.concerns.map((c: string, idx: number) => (
                    <p key={idx}>• {c}</p>
                  ))}
                </div>
              )}
            </div>

            <div className="lg:col-span-7 rounded-3xl border border-sky-100 bg-white p-6 shadow-sm">
              <div className="flex items-center gap-2 mb-3">
                <Sparkles className="h-4 w-4 text-blue-600" />
                <h3 className="text-base font-bold text-slate-900">
                  Local SHAP Feature Attributions
                </h3>
              </div>
              {result.shap_factors?.length > 0 ? (
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={result.shap_factors.slice(0, 8)}
                      layout="vertical"
                      margin={{ left: 90, right: 20 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis type="number" tick={{ fontSize: 11 }} />
                      <YAxis
                        type="category"
                        dataKey="feature"
                        width={130}
                        tick={{ fontSize: 11 }}
                      />
                      <Tooltip />
                      <Bar dataKey="shap_value" radius={[0, 4, 4, 0]}>
                        {result.shap_factors.slice(0, 8).map((entry: any, i: number) => (
                          <Cell
                            key={i}
                            fill={entry.shap_value >= 0 ? "#e11d48" : "#0284c7"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="text-sm text-slate-500">SHAP values unavailable for this request.</p>
              )}
            </div>
          </div>

          {/* Counterfactuals */}
          {result.counterfactuals?.length > 0 && (
            <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
              <h3 className="text-base font-bold text-slate-900">
                Counterfactual Recourse Options
              </h3>
              <div className="grid gap-3 md:grid-cols-3">
                {result.counterfactuals.slice(0, 3).map((cf: any, idx: number) => (
                  <div
                    key={idx}
                    className="bg-card-ice rounded-2xl border border-sky-200 p-4 space-y-2"
                  >
                    <div className="text-xs font-bold text-blue-700">
                      Option {idx + 1}: {cf.parameter}
                    </div>
                    <div className="text-sm text-slate-800">
                      {Number(cf.current_value).toLocaleString()} →{" "}
                      <strong>{Number(cf.suggested_value).toLocaleString()}</strong>
                      {typeof cf.change_percent === "number" && cf.change_percent !== 0 && (
                        <span className="ml-1 text-xs text-slate-500">
                          ({cf.change_percent > 0 ? "+" : ""}
                          {cf.change_percent.toFixed(0)}%)
                        </span>
                      )}
                    </div>
                    <div className="text-xs font-semibold text-emerald-700">
                      New default risk: {(Number(cf.new_probability) * 100).toFixed(1)}% (YES)
                    </div>
                    <p className="text-xs text-slate-600">{cf.action}</p>
                    {["AMT_ANNUITY", "AMT_CREDIT", "AMT_INCOME_TOTAL"].includes(cf.feature_name) && (
                      <button
                        type="button"
                        onClick={() => applyCounterfactual(cf)}
                        className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-700"
                      >
                        Apply Target to Form
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Interactive What-If Simulator */}
          <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
            <div className="flex items-center gap-2">
              <Sliders className="h-4 w-4 text-blue-600" />
              <h3 className="text-base font-bold text-slate-900">Interactive What-If Simulator</h3>
            </div>
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="block text-xs font-semibold text-slate-600 mb-1">
                  Loan Amount
                </label>
                <input
                  type="number"
                  value={simCredit}
                  onChange={(e) => setSimCredit(Number(e.target.value))}
                  className="w-full rounded-xl border border-sky-200 px-3 py-2 text-sm"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-600 mb-1">
                  Annual Installment
                </label>
                <input
                  type="number"
                  value={simAnnuity}
                  onChange={(e) => setSimAnnuity(Number(e.target.value))}
                  className="w-full rounded-xl border border-sky-200 px-3 py-2 text-sm"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-600 mb-1">
                  Annual Income
                </label>
                <input
                  type="number"
                  value={simIncome}
                  onChange={(e) => setSimIncome(Number(e.target.value))}
                  className="w-full rounded-xl border border-sky-200 px-3 py-2 text-sm"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-600 mb-1">
                  Property Owner
                </label>
                <select
                  value={simProperty}
                  onChange={(e) => setSimProperty(e.target.value)}
                  className="w-full rounded-xl border border-sky-200 px-3 py-2 text-sm"
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                </select>
              </div>
            </div>
            <button
              type="button"
              onClick={handleSimulate}
              disabled={simLoading}
              className="rounded-xl bg-sky-600 px-4 py-2 text-xs font-bold text-white hover:bg-sky-700 disabled:opacity-60"
            >
              {simLoading ? "Simulating..." : "Run What-If Simulation"}
            </button>

            {simResult && (
              <div className="grid gap-4 sm:grid-cols-3 pt-2">
                <MetricCard
                  label="Original PD"
                  value={`${(simResult.original_probability * 100).toFixed(1)}%`}
                  tone="blue"
                />
                <MetricCard
                  label="Simulated PD"
                  value={`${(simResult.simulated_probability * 100).toFixed(1)}%`}
                  subtext={`Delta: ${(simResult.probability_delta * 100).toFixed(2)} pp`}
                  tone={simResult.simulated_recommendation === "YES" ? "emerald" : "rose"}
                />
                <MetricCard
                  label="Simulated Decision"
                  value={simResult.simulated_recommendation}
                  subtext={simResult.simulated_risk_category}
                  tone={simResult.simulated_recommendation === "YES" ? "emerald" : "rose"}
                />
              </div>
            )}
          </div>

          {/* Summary & Exports */}
          <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h3 className="text-base font-bold text-slate-900">
                Bank Officer Assessment Summary
              </h3>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() =>
                    apiDownload(
                      "/api/credit-risk/applicant/export/csv",
                      buildPayload(),
                      "credit_assessment.csv"
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-sky-50 px-3.5 py-2 text-xs font-semibold text-blue-700 hover:bg-sky-100"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download CSV
                </button>
                <button
                  type="button"
                  onClick={() =>
                    apiDownload(
                      "/api/credit-risk/applicant/export/pdf",
                      buildPayload(),
                      "credit_assessment.pdf"
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-xl bg-blue-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-800"
                >
                  <FileText className="h-3.5 w-3.5" />
                  Download PDF
                </button>
              </div>
            </div>
            <DataTable rows={result.summary_rows || []} />
          </div>
        </div>
      )}
    </div>
  );
}

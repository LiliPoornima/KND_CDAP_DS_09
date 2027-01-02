/**
 * Component 1 · Applicant credit risk assessment (Home Credit 2024 models).
 *
 * Mirrors the Streamlit form in frontend/components/credit_risk_assessment.py:
 * the server (frontend/api/routes_credit_risk.py) runs the same assessment, so
 * both sites give the same estimate, reasons, suggestion and report.
 */
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Download,
  FileText,
  Info,
  Sliders,
  XCircle,
} from "lucide-react";
import { apiDownload, apiGet, apiPost } from "../api/client";
import { useLoanCase } from "../context/LoanCaseContext";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import DataTable from "../components/DataTable";
import AssessmentProgressBar from "../components/AssessmentProgressBar";
import NextStepReminderModal from "../components/NextStepReminderModal";

const RAISES = "#c2570c";
const LOWERS = "#1769aa";
const SUGGESTION_GIVE = "Give the loan";
const SUGGESTION_DECLINE = "Don't give this loan as requested";

// ----------------------------------------------------------------- Server types

interface LoanType {
  label: string;
  code: string;
  has_goods_price: boolean;
  has_interest_rate: boolean;
  default_rate: number;
}

interface RecordField {
  column: string;
  label: string;
  kind: "count" | "percent" | "amount";
  default: number;
}

interface RecordType {
  data_type: string;
  name: string;
  help: string;
  fields: RecordField[];
}

interface Schema {
  loan_types: LoanType[];
  income_types: string[];
  not_employed: string[];
  family_states: string[];
  records: RecordType[];
  credit_history: string[];
  decisions: string[];
  defaults: Record<string, number>;
  hints: Record<string, string>;
  levels: { average_from: number; higher_from: number };
}

interface Reason {
  feature: string;
  reason: string;
  points: number;
  type: string;
  stable_in: number;
  stability: string;
}

interface LoanOption {
  parameter: string;
  feature_name: string;
  current_value: number;
  suggested_value: number;
  new_probability: number;
  new_level: string;
  form_changes: Partial<Record<"requested_credit" | "instalment" | "income", number>>;
  removes_serious: boolean;
}

interface AssessmentResult {
  applicant_reference: string;
  probability: number;
  probability_without: number;
  threshold: number;
  average_from: number;
  level: string;
  level_without: string;
  suggestion: string;
  suggestion_without: string;
  suggestion_advice: string;
  recommendation: string;
  serious: string[];
  warnings: string[];
  evidence: string;
  high_estimate_note: string | null;
  records_entered: boolean;
  ratios: {
    instalment_to_income: number;
    loan_to_income: number;
    typical_instalment_to_income: number;
    typical_loan_to_income: number;
  };
  reasons: {
    typical: number;
    change: number;
    raises: Reason[];
    lowers: Reason[];
    by_type: { type: string; points: number }[];
    all: Reason[];
    personal_note: boolean;
  } | null;
  reason_error: string | null;
  options: LoanOption[];
  is_higher: boolean;
  checks: string[];
  summary_rows: Record<string, unknown>[];
  case_summary: {
    probability: number;
    threshold: number;
    recommendation: string;
    riskCategory: string;
    requestedCredit: number;
    income: number;
    annuity: number;
    affordabilityConcerns: string[];
  };
}

interface SimulationResult {
  original_probability: number;
  simulated_probability: number;
  change_points: number;
  simulated_level: string;
}

// ----------------------------------------------------------------- Form state

interface RecordState {
  has: boolean;
  values: Record<string, string>;
}

interface FormState {
  applicant_reference: string;
  loan_type: string;
  requested_credit: string;
  instalment: string;
  term: string;
  goods_price: string;
  down_payment: string;
  interest_rate: string;
  pre_offered: boolean;
  income: string;
  income_type: string;
  family: string;
  employment_known: boolean;
  years_employed: string;
  records: Record<string, RecordState>;
  debts_provided: boolean;
  repayments: string;
  outstanding_balance: string;
  missed_payments: string;
  credit_history: string;
}

function initialForm(schema: Schema, reference: string): FormState {
  const d = schema.defaults;
  const loan = schema.loan_types[0];
  return {
    applicant_reference: reference || "Applicant 001",
    loan_type: loan.label,
    requested_credit: String(d.requested_credit),
    instalment: String(d.instalment),
    term: String(d.term),
    goods_price: String(d.goods_price),
    down_payment: String(d.down_payment),
    interest_rate: String(loan.default_rate),
    pre_offered: false,
    income: String(d.income),
    income_type: schema.income_types[0],
    family: schema.family_states[0],
    employment_known: true,
    years_employed: String(d.years_employed),
    records: Object.fromEntries(
      schema.records.map((r) => [
        r.data_type,
        {
          has: false,
          values: Object.fromEntries(r.fields.map((f) => [f.column, String(f.default)])),
        },
      ])
    ),
    debts_provided: false,
    repayments: "0",
    outstanding_balance: "0",
    missed_payments: "0",
    credit_history: schema.credit_history[0],
  };
}

function number(value: string): number {
  return value.trim() === "" ? NaN : Number(value);
}

function buildPayload(form: FormState, schema: Schema) {
  const loan = schema.loan_types.find((l) => l.label === form.loan_type) || schema.loan_types[0];
  return {
    applicant_reference: form.applicant_reference.trim() || "Applicant",
    loan_type: form.loan_type,
    requested_credit: number(form.requested_credit),
    instalment: number(form.instalment),
    term: Math.round(number(form.term)),
    goods_price: loan.has_goods_price ? number(form.goods_price) : null,
    down_payment: number(form.down_payment),
    interest_rate: loan.has_interest_rate ? number(form.interest_rate) : null,
    pre_offered: form.pre_offered,
    income: number(form.income),
    income_type: form.income_type,
    family: form.family,
    employment_known: form.employment_known,
    years_employed: number(form.years_employed),
    records: Object.fromEntries(
      Object.entries(form.records).map(([type, record]) => [
        type,
        {
          has_record: record.has,
          values: record.has
            ? Object.fromEntries(Object.entries(record.values).map(([k, v]) => [k, number(v)]))
            : {},
        },
      ])
    ),
    debts: {
      provided: form.debts_provided,
      repayments: number(form.repayments) || 0,
      outstanding_balance: number(form.outstanding_balance) || 0,
      missed_payments: Math.round(number(form.missed_payments) || 0),
      credit_history: form.credit_history,
    },
  };
}

/** The first blank or non-numeric required amount, or null if all are fine. */
function missingNumber(form: FormState, schema: Schema): string | null {
  const loan = schema.loan_types.find((l) => l.label === form.loan_type) || schema.loan_types[0];
  const required: [string, string][] = [
    ["Requested loan amount", form.requested_credit],
    ["Monthly instalment", form.instalment],
    ["Number of instalments", form.term],
    ["Down payment", form.down_payment],
    ["Monthly income", form.income],
  ];
  if (loan.has_goods_price) required.push(["Price of the goods", form.goods_price]);
  if (loan.has_interest_rate) required.push(["Interest rate", form.interest_rate]);
  if (form.employment_known) required.push(["Years with the current employer", form.years_employed]);
  for (const record of schema.records) {
    const state = form.records[record.data_type];
    if (!state?.has) continue;
    for (const field of record.fields) {
      required.push([`${record.name}: ${field.label}`, state.values[field.column] ?? ""]);
    }
  }
  const bad = required.find(([, value]) => Number.isNaN(number(value)) || number(value) < 0);
  return bad ? bad[0] : null;
}

// ----------------------------------------------------------------- Small pieces

const INPUT =
  "w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none disabled:opacity-50";
const CARD = "rounded-3xl border border-sky-100 bg-white p-6 shadow-sm";

function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <label className="block">
      <span className="mb-1 block text-xs font-semibold text-slate-700" title={hint}>
        {label}
        {hint && <Info className="ml-1 inline h-3 w-3 text-slate-400" />}
      </span>
      {children}
    </label>
  );
}

function NumberInput({
  value,
  onChange,
  step = 1,
  max,
  disabled,
  label,
}: {
  value: string;
  onChange: (v: string) => void;
  step?: number;
  max?: number;
  disabled?: boolean;
  label: string;
}) {
  return (
    <input
      type="number"
      min={0}
      max={max}
      step={step}
      value={value}
      disabled={disabled}
      aria-label={label}
      onChange={(e) => onChange(e.target.value)}
      className={INPUT}
    />
  );
}

function percent(value: number, digits = 1): string {
  return `${(value * 100).toFixed(digits)}%`;
}

function amount(value: number): string {
  return Math.round(value).toLocaleString();
}

function signed(value: number, digits = 1): string {
  return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;
}

function levelTone(level: string): "emerald" | "amber" | "rose" {
  return level === "Lower" ? "emerald" : level === "Average" ? "amber" : "rose";
}

function suggestionStyle(suggestion: string) {
  if (suggestion === SUGGESTION_GIVE) {
    return {
      box: "border-emerald-200 bg-emerald-50 text-emerald-900",
      icon: <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600" />,
    };
  }
  if (suggestion === SUGGESTION_DECLINE) {
    return {
      box: "border-rose-200 bg-rose-50 text-rose-900",
      icon: <XCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />,
    };
  }
  return {
    box: "border-amber-200 bg-amber-50 text-amber-900",
    icon: <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />,
  };
}

function PointsChart({
  rows,
  labelKey,
  height,
  labelWidth,
}: {
  rows: { label: string; points: number }[];
  labelKey: string;
  height: number;
  labelWidth: number;
}) {
  const limit = Math.max(0.1, ...rows.map((r) => Math.abs(r.points))) * 1.3;
  return (
    <div style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ left: 8, right: 40, top: 4, bottom: 4 }}>
          <CartesianGrid horizontal={false} stroke="#e2e8f0" />
          <XAxis
            type="number"
            domain={[-limit, limit]}
            tickFormatter={(v: number) => signed(v)}
            tick={{ fontSize: 11 }}
          />
          <YAxis type="category" dataKey="label" width={labelWidth} tick={{ fontSize: 11 }} />
          <ReferenceLine x={0} stroke="#94a3b8" />
          <Tooltip
            formatter={(v: number) => [`${signed(v, 2)} points`, labelKey]}
            cursor={{ fill: "rgba(148,163,184,0.12)" }}
          />
          <Bar dataKey="points" radius={4} barSize={14}>
            {rows.map((r, i) => (
              <Cell key={i} fill={r.points > 0 ? RAISES : LOWERS} />
            ))}
            <LabelList
              dataKey="points"
              position="right"
              formatter={(v: number) => signed(v)}
              style={{ fontSize: 11, fill: "#172b4d" }}
            />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

// ----------------------------------------------------------------- Page

export default function ApplicantCreditPage() {
  const { loanCase, recordCreditRisk } = useLoanCase();
  const [schema, setSchema] = useState<Schema | null>(null);
  const [form, setForm] = useState<FormState | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AssessmentResult | null>(null);
  const [assessedPayload, setAssessedPayload] = useState<ReturnType<typeof buildPayload> | null>(null);
  const [formUpdated, setFormUpdated] = useState(false);
  const [showNextReminder, setShowNextReminder] = useState(false);
  const [showAllFactors, setShowAllFactors] = useState(false);
  const [showReport, setShowReport] = useState(false);
  const [decision, setDecision] = useState("");
  const [notes, setNotes] = useState("");
  const [sim, setSim] = useState({ requested_credit: "", instalment: "", income: "" });
  const [simResult, setSimResult] = useState<SimulationResult | null>(null);
  const [simLoading, setSimLoading] = useState(false);

  useEffect(() => {
    apiGet<Schema>("/api/credit-risk/applicant/schema")
      .then((s) => {
        setSchema(s);
        setForm(initialForm(s, loanCase.applicantReference));
        setDecision(s.decisions[0]);
      })
      .catch((e) => setError(e.message));
    // The schema is loaded once; the loan case reference only sets the first value.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (!schema || !form) {
    return (
      <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
        <AssessmentProgressBar currentStep={1} />
        {error ? (
          <div className="rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
            {error}
          </div>
        ) : (
          <div className="rounded-2xl border border-sky-100 bg-white p-8 text-center text-sm text-slate-500">
            Loading the assessment form…
          </div>
        )}
      </div>
    );
  }

  const loan = schema.loan_types.find((l) => l.label === form.loan_type) || schema.loan_types[0];
  const notEmployed = schema.not_employed.includes(form.income_type);

  function update<K extends keyof FormState>(key: K, value: FormState[K]) {
    setForm((prev) => (prev ? { ...prev, [key]: value } : prev));
  }

  function updateRecord(type: string, change: Partial<RecordState>) {
    setForm((prev) =>
      prev
        ? { ...prev, records: { ...prev.records, [type]: { ...prev.records[type], ...change } } }
        : prev
    );
  }

  function chooseLoanType(label: string) {
    const chosen = schema!.loan_types.find((l) => l.label === label)!;
    setForm((prev) =>
      prev ? { ...prev, loan_type: label, interest_rate: String(chosen.default_rate) } : prev
    );
  }

  function loadExample(withRecords: boolean) {
    const base = initialForm(schema!, form!.applicant_reference);
    if (withRecords) {
      for (const type of ["credit bureau records", "previous applications", "instalment payments"]) {
        if (base.records[type]) base.records[type].has = true;
      }
    }
    setForm(base);
    setResult(null);
    setError(null);
  }

  async function handleAssess(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    const bad = missingNumber(form!, schema!);
    if (bad) {
      setError(`Please enter a valid number for ${bad}.`);
      return;
    }
    const payload = buildPayload(form!, schema!);
    setLoading(true);
    try {
      const data = await apiPost<AssessmentResult>("/api/credit-risk/applicant/assess", payload);
      setResult(data);
      setAssessedPayload(payload);
      setFormUpdated(false);
      setShowAllFactors(false);
      setShowReport(false);
      setDecision(schema!.decisions[0]);
      setNotes("");
      setSim({
        requested_credit: form!.requested_credit,
        instalment: form!.instalment,
        income: form!.income,
      });
      setSimResult(null);
      recordCreditRisk(data.case_summary, payload.applicant_reference || loanCase.applicantReference);
      if (!loanCase.financialInclusion || !loanCase.financialWellbeing) {
        setShowNextReminder(true);
      }
    } catch (err: any) {
      setError(err.message || "The assessment failed.");
    } finally {
      setLoading(false);
    }
  }

  async function handleSimulate() {
    if (!assessedPayload) return;
    setSimLoading(true);
    try {
      const data = await apiPost<SimulationResult>("/api/credit-risk/applicant/simulate", {
        ...assessedPayload,
        sim_requested_credit: number(sim.requested_credit),
        sim_instalment: number(sim.instalment),
        sim_income: number(sim.income),
      });
      setSimResult(data);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setSimLoading(false);
    }
  }

  function applyOption(option: LoanOption) {
    setForm((prev) => {
      if (!prev) return prev;
      const next = { ...prev };
      for (const [field, value] of Object.entries(option.form_changes)) {
        next[field as "requested_credit" | "instalment" | "income"] = String(value);
      }
      return next;
    });
    setFormUpdated(true);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  async function download(kind: "csv" | "pdf") {
    if (!assessedPayload) return;
    try {
      await apiDownload(
        `/api/credit-risk/applicant/export/${kind}`,
        { ...assessedPayload, decision, notes },
        `credit_assessment.${kind}`
      );
    } catch (err: any) {
      setError(err.message);
    }
  }

  const style = result ? suggestionStyle(result.suggestion) : null;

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
        eyebrow="Step 1 of 3 · Component 01 · Credit Risk"
        title="Applicant Credit Risk Assessment"
        subtitle="For applicants with little or no credit history. Enter the application to see how risky it looks, why, and what to check. You make the lending decision."
        actions={
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => loadExample(false)}
              className="rounded-xl border border-sky-200 bg-white px-4 py-2 text-xs font-semibold text-blue-700 shadow-sm transition hover:bg-sky-50"
            >
              Thin-file example
            </button>
            <button
              type="button"
              onClick={() => loadExample(true)}
              className="rounded-xl border border-sky-200 bg-white px-4 py-2 text-xs font-semibold text-blue-700 shadow-sm transition hover:bg-sky-50"
            >
              Example with records
            </button>
          </div>
        }
      />

      {error && (
        <div className="flex items-start gap-2.5 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      )}
      {formUpdated && (
        <div className="flex items-start gap-2.5 rounded-2xl border border-sky-200 bg-sky-50 p-4 text-sm text-slate-800">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
          <span>
            The form now has the new value. Select <strong>Assess application</strong> again to update
            the result.
          </span>
        </div>
      )}

      {/* ------------------------------------------------------------ FORM */}
      <form onSubmit={handleAssess} className={`${CARD} space-y-6 sm:p-8`}>
        <div className="flex flex-wrap items-start justify-between gap-2 border-b border-sky-100 pb-4">
          <div>
            <h2 className="text-lg font-bold text-slate-900">Application</h2>
            <p className="text-xs text-slate-500">
              No credit history is needed: past records are optional. {schema.hints.amounts}
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              setForm(initialForm(schema, ""));
              setResult(null);
              setError(null);
              setFormUpdated(false);
            }}
            className="text-xs font-semibold text-blue-600 hover:underline"
          >
            Reset form
          </button>
        </div>

        <div className="max-w-sm">
          <Field label="Applicant reference">
            <input
              type="text"
              value={form.applicant_reference}
              onChange={(e) => update("applicant_reference", e.target.value)}
              className={INPUT}
            />
          </Field>
        </div>

        {/* Loan */}
        <section className="space-y-4">
          <h3 className="text-sm font-bold text-slate-900">Loan</h3>
          <div className="flex flex-wrap gap-2" role="radiogroup" aria-label="Loan type">
            {schema.loan_types.map((l) => (
              <button
                key={l.label}
                type="button"
                role="radio"
                aria-checked={form.loan_type === l.label}
                onClick={() => chooseLoanType(l.label)}
                className={`rounded-xl px-4 py-2 text-xs font-semibold transition ${
                  form.loan_type === l.label
                    ? "bg-gradient-to-r from-blue-700 to-sky-500 text-white shadow-sm"
                    : "border border-sky-200 bg-white text-slate-700 hover:bg-sky-50"
                }`}
              >
                {l.label}
              </button>
            ))}
          </div>
          <div className="grid gap-4 sm:grid-cols-3">
            <Field label="Requested loan amount" hint={schema.hints.requested_credit}>
              <NumberInput
                label="Requested loan amount"
                value={form.requested_credit}
                onChange={(v) => update("requested_credit", v)}
                step={1000}
              />
            </Field>
            <Field label="Monthly instalment" hint={schema.hints.instalment}>
              <NumberInput
                label="Monthly instalment"
                value={form.instalment}
                onChange={(v) => update("instalment", v)}
                step={100}
              />
            </Field>
            <Field label="Number of instalments">
              <NumberInput label="Number of instalments" value={form.term} onChange={(v) => update("term", v)} />
            </Field>
            <Field label="Price of the goods">
              {loan.has_goods_price ? (
                <NumberInput
                  label="Price of the goods"
                  value={form.goods_price}
                  onChange={(v) => update("goods_price", v)}
                  step={1000}
                />
              ) : (
                <p className="py-2 text-xs text-slate-500">Cash loans have no goods price.</p>
              )}
            </Field>
            <Field label="Down payment">
              <NumberInput
                label="Down payment"
                value={form.down_payment}
                onChange={(v) => update("down_payment", v)}
                step={1000}
              />
            </Field>
            <Field label="Interest rate (% a year)" hint={schema.hints.interest_rate}>
              {loan.has_interest_rate ? (
                <NumberInput
                  label="Interest rate (% a year)"
                  value={form.interest_rate}
                  onChange={(v) => update("interest_rate", v)}
                  max={100}
                />
              ) : (
                <p className="py-2 text-xs text-slate-500">
                  Revolving loans have no fixed interest rate in the data.
                </p>
              )}
            </Field>
          </div>
          <label className="flex items-center gap-2.5 text-sm text-slate-800" title={schema.hints.pre_offered}>
            <input
              type="checkbox"
              checked={form.pre_offered}
              onChange={(e) => update("pre_offered", e.target.checked)}
              className="h-4 w-4 rounded border-sky-300 text-blue-600"
            />
            The lender offered this loan to the applicant first (pre-offered)
          </label>
        </section>

        {/* Applicant */}
        <section className="space-y-4 border-t border-sky-100 pt-5">
          <h3 className="text-sm font-bold text-slate-900">Applicant</h3>
          <div className="grid gap-4 sm:grid-cols-3">
            <Field label="Monthly income" hint={schema.hints.income}>
              <NumberInput
                label="Monthly income"
                value={form.income}
                onChange={(v) => update("income", v)}
                step={1000}
              />
            </Field>
            <Field label="Income type">
              <select
                value={form.income_type}
                onChange={(e) => update("income_type", e.target.value)}
                className={INPUT}
              >
                {schema.income_types.map((o) => (
                  <option key={o}>{o}</option>
                ))}
              </select>
            </Field>
            <Field label="Family status">
              <select value={form.family} onChange={(e) => update("family", e.target.value)} className={INPUT}>
                {schema.family_states.map((o) => (
                  <option key={o}>{o}</option>
                ))}
              </select>
            </Field>
            <label className="flex items-center gap-2.5 self-end pb-2 text-sm text-slate-800">
              <input
                type="checkbox"
                checked={form.employment_known && !notEmployed}
                disabled={notEmployed}
                onChange={(e) => update("employment_known", e.target.checked)}
                className="h-4 w-4 rounded border-sky-300 text-blue-600"
              />
              Employment start is known
            </label>
            <Field label="Years with the current employer">
              <NumberInput
                label="Years with the current employer"
                value={form.years_employed}
                onChange={(v) => update("years_employed", v)}
                disabled={!form.employment_known || notEmployed}
              />
            </Field>
          </div>
        </section>

        {/* Past records */}
        <section className="space-y-3 border-t border-sky-100 pt-5">
          <div>
            <h3 className="text-sm font-bold text-slate-900">Past records (optional)</h3>
            <p className="text-xs text-slate-500">
              Tick each type of record the applicant has and fill it in. A type that is not ticked counts
              as <strong>no record</strong>, not as zero.
            </p>
          </div>
          <div className="grid gap-3 lg:grid-cols-2">
            {schema.records.map((record) => {
              const state = form.records[record.data_type];
              return (
                <div key={record.data_type} className="rounded-2xl border border-sky-100 bg-sky-50/40 p-4">
                  <label className="flex items-start gap-2.5 text-sm font-semibold text-slate-800">
                    <input
                      type="checkbox"
                      checked={state.has}
                      onChange={(e) => updateRecord(record.data_type, { has: e.target.checked })}
                      className="mt-0.5 h-4 w-4 rounded border-sky-300 text-blue-600"
                    />
                    <span>
                      {record.name}: the applicant has a record
                      <span className="block text-xs font-normal text-slate-500">{record.help}</span>
                    </span>
                  </label>
                  {state.has && (
                    <div className="mt-3 grid gap-3 sm:grid-cols-3">
                      {record.fields.map((f) => (
                        <Field key={f.column} label={f.label}>
                          <NumberInput
                            label={f.label}
                            value={state.values[f.column]}
                            max={f.kind === "percent" ? 100 : undefined}
                            step={f.kind === "amount" ? 1000 : 1}
                            onChange={(v) =>
                              updateRecord(record.data_type, {
                                values: { ...state.values, [f.column]: v },
                              })
                            }
                          />
                        </Field>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        {/* Existing debts */}
        <section className="rounded-2xl border border-sky-100 bg-sky-50/50 p-4">
          <label className="flex items-start gap-2.5 text-sm font-semibold text-slate-800">
            <input
              type="checkbox"
              checked={form.debts_provided}
              onChange={(e) => update("debts_provided", e.target.checked)}
              className="mt-0.5 h-4 w-4 rounded border-sky-300 text-blue-600"
            />
            <span>
              Existing debts and repayment record (optional)
              <span className="block text-xs font-normal text-slate-500">
                The model does not use these. They are added to your checks, your warnings, and the
                report.
              </span>
            </span>
          </label>
          {form.debts_provided && (
            <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <Field label="Other monthly debt repayments">
                <NumberInput
                  label="Other monthly debt repayments"
                  value={form.repayments}
                  onChange={(v) => update("repayments", v)}
                  step={100}
                />
              </Field>
              <Field label="Outstanding loan balances">
                <NumberInput
                  label="Outstanding loan balances"
                  value={form.outstanding_balance}
                  onChange={(v) => update("outstanding_balance", v)}
                  step={1000}
                />
              </Field>
              <Field label="Missed payments">
                <NumberInput
                  label="Missed payments"
                  value={form.missed_payments}
                  onChange={(v) => update("missed_payments", v)}
                />
              </Field>
              <Field label="Known credit record">
                <select
                  value={form.credit_history}
                  onChange={(e) => update("credit_history", e.target.value)}
                  className={INPUT}
                >
                  {schema.credit_history.map((o) => (
                    <option key={o}>{o}</option>
                  ))}
                </select>
              </Field>
            </div>
          )}
        </section>

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-6 py-3 text-sm font-bold text-white shadow-md shadow-blue-600/25 transition hover:from-blue-800 hover:to-sky-600 disabled:opacity-60"
          >
            {loading ? "Assessing… the first time takes a minute" : "Assess application"}
          </button>
        </div>
      </form>

      {!result && !loading && (
        <p className="text-sm text-slate-500">
          Fill in the form and select <strong>Assess application</strong>.
        </p>
      )}

      {/* ------------------------------------------------------------ RESULT */}
      {result && style && (
        <div className="space-y-6">
          <h2 className="text-xl font-bold text-slate-900">Result: {result.applicant_reference}</h2>

          <div className={`flex items-start gap-3 rounded-2xl border p-5 ${style.box}`}>
            {style.icon}
            <div className="space-y-2 text-sm">
              <p>
                <strong>Suggestion: {result.suggestion}.</strong> {result.suggestion_advice}
              </p>
              {result.serious.length + result.warnings.length > 0 ? (
                <div>
                  <p className="font-semibold">Why this suggestion:</p>
                  <ul className="ml-5 list-disc space-y-0.5">
                    {result.serious.map((text, i) => (
                      <li key={`s${i}`}>
                        <strong>Serious:</strong> {text}
                      </li>
                    ))}
                    {result.warnings.map((text, i) => (
                      <li key={`w${i}`}>{text}</li>
                    ))}
                  </ul>
                </div>
              ) : (
                <p>
                  <strong>Why this suggestion:</strong> {result.level} risk and no warnings.
                </p>
              )}
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              label="Estimated risk"
              value={percent(result.probability)}
              subtext="Chance of payment difficulty"
              tone={levelTone(result.level)}
            />
            <MetricCard
              label="Risk level"
              value={result.level}
              subtext={`Lower < ${percent(result.average_from)} · Higher ≥ ${percent(result.threshold, 0)}`}
              tone={levelTone(result.level)}
            />
            <MetricCard
              label="Instalment / income"
              value={percent(result.ratios.instalment_to_income, 0)}
              subtext={`Typical: ${percent(result.ratios.typical_instalment_to_income, 0)}`}
              tone="blue"
            />
            <MetricCard
              label="Loan / monthly income"
              value={`${result.ratios.loan_to_income.toFixed(1)}×`}
              subtext={`Typical: ${result.ratios.typical_loan_to_income.toFixed(1)}×`}
              tone="sky"
            />
          </div>
          <p className="text-sm text-slate-700">
            <strong>What this means:</strong> {result.evidence}. The levels are research levels, not your
            bank's lending policy.
          </p>
          {result.high_estimate_note && (
            <div className="rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900">
              {result.high_estimate_note}
            </div>
          )}

          {/* With and without past records */}
          <div className={`${CARD} space-y-3`}>
            <h3 className="text-base font-bold text-slate-900">With and without past records</h3>
            <DataTable
              rows={[
                {
                  Model: "Application details only",
                  "Estimated risk": percent(result.probability_without),
                  "Risk level": result.level_without,
                  Suggestion: result.suggestion_without,
                },
                {
                  Model: "With past records",
                  "Estimated risk": percent(result.probability),
                  "Risk level": result.level,
                  Suggestion: result.suggestion,
                },
              ]}
            />
            <p className="text-xs text-slate-500">
              Both models were trained on the same applicants. The second one also uses the past records
              entered above; a type that is not ticked counts as no record.
            </p>
          </div>

          {/* Why this result */}
          <div className={`${CARD} space-y-4`}>
            <h3 className="text-base font-bold text-slate-900">Why this result?</h3>
            {result.reason_error && (
              <p className="text-sm text-rose-700">The reasons could not be calculated: {result.reason_error}</p>
            )}
            {result.reasons && (
              <>
                <p className="text-sm text-slate-700">
                  A typical applicant scores about <strong>{result.reasons.typical.toFixed(1)}%</strong>.
                  This applicant's details change that by{" "}
                  <strong>{signed(result.reasons.change)} points</strong>, to{" "}
                  <strong>{percent(result.probability)}</strong>.
                </p>
                <div className="grid gap-4 md:grid-cols-2">
                  {(
                    [
                      ["▲ Raises the risk", result.reasons.raises],
                      ["▼ Lowers the risk", result.reasons.lowers],
                    ] as const
                  ).map(([title, rows]) => (
                    <div key={title} className="rounded-2xl border border-sky-100 bg-sky-50/40 p-4">
                      <p className="mb-2 text-sm font-bold text-slate-900">{title}</p>
                      {rows.length === 0 ? (
                        <p className="text-sm text-slate-500">Nothing important</p>
                      ) : (
                        <ul className="space-y-2">
                          {rows.map((r) => (
                            <li key={r.feature} className="text-sm text-slate-800">
                              {r.reason} ({signed(r.points)} points)
                              <span className="block text-xs text-slate-500">
                                {r.type} ·{" "}
                                <span
                                  className={
                                    r.stability.toLowerCase().startsWith("check")
                                      ? "font-semibold text-amber-700"
                                      : ""
                                  }
                                >
                                  {r.stability}
                                </span>
                              </span>
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  ))}
                </div>
                {result.reasons.personal_note && (
                  <p className="text-xs text-slate-500">
                    Personal details such as family status or education can appear here because the model
                    uses them. They are not a fair reason to decline.
                  </p>
                )}
                {result.reasons.by_type.length > 0 && (
                  <div>
                    <p className="mb-1 text-sm font-semibold text-slate-900">
                      Which data types drove the result?
                    </p>
                    <PointsChart
                      rows={result.reasons.by_type.map((r) => ({ label: r.type, points: r.points }))}
                      labelKey="Total effect"
                      height={60 + 34 * result.reasons.by_type.length}
                      labelWidth={190}
                    />
                  </div>
                )}
                <p className="text-xs text-slate-500">
                  Stable means all five models trained on other samples also put this reason in their top
                  10. Check by hand means two or fewer did. These cut-offs are our choice.
                </p>
                <button
                  type="button"
                  onClick={() => setShowAllFactors((v) => !v)}
                  className="text-xs font-semibold text-blue-600 hover:underline"
                >
                  {showAllFactors ? "Hide every factor" : "See every factor"}
                </button>
                {showAllFactors && (
                  <div>
                    <PointsChart
                      rows={result.reasons.all.map((r) => ({ label: r.reason, points: r.points }))}
                      labelKey="Effect"
                      height={50 + 28 * result.reasons.all.length}
                      labelWidth={300}
                    />
                    <p className="text-xs text-slate-500">
                      Orange raises the estimate and blue lowers it, compared with a typical applicant (SHAP
                      values). This explains the model, not what causes difficulty.
                    </p>
                  </div>
                )}
              </>
            )}
          </div>

          {/* What could change it */}
          <div className={`${CARD} space-y-4`}>
            <h3 className="text-base font-bold text-slate-900">What could change it?</h3>
            {result.is_higher && !result.options.some((o) => !o.removes_serious) && (
              <p className="text-sm text-slate-700">
                No single change that was tried moves the estimate out of the Higher level. Try a
                combination below.
              </p>
            )}
            {result.is_higher && result.options.some((o) => !o.removes_serious) && (
              <p className="text-sm text-slate-700">
                Any one of these changes would move the estimate out of the Higher level:
              </p>
            )}
            {!result.is_higher && result.options.length === 0 && (
              <p className="text-sm text-slate-700">
                The risk is not Higher, so no change is needed. You can try other amounts below.
              </p>
            )}
            {result.options.length > 0 && (
              <ul className="space-y-2">
                {result.options.map((o) => (
                  <li
                    key={o.parameter}
                    className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-sky-100 bg-sky-50/40 px-4 py-3"
                  >
                    <span className="text-sm text-slate-800">
                      <strong>{o.parameter}:</strong> {amount(o.current_value)} →{" "}
                      <strong>{amount(o.suggested_value)}</strong> (new estimate{" "}
                      {percent(o.new_probability)}, {o.new_level})
                      {o.removes_serious && ". This removes the serious warning."}
                    </span>
                    {Object.keys(o.form_changes).length > 0 && (
                      <button
                        type="button"
                        onClick={() => applyOption(o)}
                        className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-700"
                      >
                        Use in form
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            )}
            {(result.is_higher || result.options.length > 0) && (
              <p className="text-xs text-slate-500">
                A longer repayment period lowers each instalment but usually raises total interest. Income
                can include a co-borrower if it can be verified. These changes lower the model's estimate;
                they do not guarantee repayment.
              </p>
            )}

            <div className="space-y-3 rounded-2xl border border-sky-100 p-4">
              <div className="flex items-center gap-2">
                <Sliders className="h-4 w-4 text-blue-600" />
                <p className="text-sm font-bold text-slate-900">Try other amounts</p>
              </div>
              <div className="grid gap-4 sm:grid-cols-3">
                <Field label="Loan amount">
                  <NumberInput
                    label="Simulated loan amount"
                    value={sim.requested_credit}
                    onChange={(v) => setSim((s) => ({ ...s, requested_credit: v }))}
                    step={1000}
                  />
                </Field>
                <Field label="Monthly instalment">
                  <NumberInput
                    label="Simulated monthly instalment"
                    value={sim.instalment}
                    onChange={(v) => setSim((s) => ({ ...s, instalment: v }))}
                    step={100}
                  />
                </Field>
                <Field label="Monthly income (with any co-borrower)">
                  <NumberInput
                    label="Simulated monthly income"
                    value={sim.income}
                    onChange={(v) => setSim((s) => ({ ...s, income: v }))}
                    step={1000}
                  />
                </Field>
              </div>
              <button
                type="button"
                onClick={handleSimulate}
                disabled={simLoading}
                className="rounded-xl bg-sky-600 px-4 py-2 text-xs font-bold text-white hover:bg-sky-700 disabled:opacity-60"
              >
                {simLoading ? "Scoring…" : "Score these amounts"}
              </button>
              {simResult && (
                <div className="grid gap-4 sm:grid-cols-2">
                  <MetricCard
                    label="New estimate"
                    value={percent(simResult.simulated_probability)}
                    subtext={
                      Math.abs(simResult.change_points) >= 0.05
                        ? `${signed(simResult.change_points)} points`
                        : "No change"
                    }
                    tone={levelTone(simResult.simulated_level)}
                  />
                  <MetricCard
                    label="Risk level"
                    value={simResult.simulated_level}
                    tone={levelTone(simResult.simulated_level)}
                  />
                </div>
              )}
            </div>
          </div>

          {/* Checks */}
          <div className={`${CARD} space-y-3`}>
            <h3 className="text-base font-bold text-slate-900">Check before you decide</h3>
            <ul className="ml-5 list-disc space-y-1 text-sm text-slate-800">
              {result.checks.map((check, i) => (
                <li key={i}>{check}</li>
              ))}
            </ul>
          </div>

          {/* Decision and report */}
          <div className={`${CARD} space-y-4`}>
            <h3 className="text-base font-bold text-slate-900">Your decision</h3>
            <div className="grid gap-4 md:grid-cols-3">
              <Field label="Decision">
                <select value={decision} onChange={(e) => setDecision(e.target.value)} className={INPUT}>
                  {schema.decisions.map((o) => (
                    <option key={o}>{o}</option>
                  ))}
                </select>
              </Field>
              <div className="md:col-span-2">
                <Field label="Reason for your decision">
                  <textarea
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    rows={2}
                    placeholder="For example: payslips checked, longer repayment period agreed"
                    className={INPUT}
                  />
                </Field>
              </div>
            </div>
            <p className="text-xs text-slate-500">
              The decision and reason are only added to the report you download.
            </p>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => download("pdf")}
                className="inline-flex items-center gap-1.5 rounded-xl bg-blue-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-800"
              >
                <FileText className="h-3.5 w-3.5" />
                Download report (PDF)
              </button>
              <button
                type="button"
                onClick={() => download("csv")}
                className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-sky-50 px-3.5 py-2 text-xs font-semibold text-blue-700 hover:bg-sky-100"
              >
                <Download className="h-3.5 w-3.5" />
                Download report (CSV)
              </button>
              <button
                type="button"
                onClick={() => setShowReport((v) => !v)}
                className="text-xs font-semibold text-blue-600 hover:underline"
              >
                {showReport ? "Hide the full report" : "See the full report"}
              </button>
            </div>
            {showReport && <DataTable rows={result.summary_rows} />}
          </div>

          {/* Loan case */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-emerald-200 bg-emerald-50/70 px-5 py-4 text-xs">
            <div className="space-y-0.5 text-slate-800">
              <div className="font-bold text-emerald-800">
                Step 1 complete · Credit risk saved to loan case <strong>{result.applicant_reference}</strong>
              </div>
              <p className="text-slate-600">
                Next: run Step 2 (Financial Inclusion) and Step 3 (Financial Well-being) for additional
                lending support.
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
                to="/credit-risk"
                className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white px-3.5 py-2 font-semibold text-blue-700 hover:bg-sky-100"
              >
                See the research results
              </Link>
            </div>
          </div>

          <p className="text-xs text-slate-500">
            Research prototype trained on public Home Credit data from one consumer lender. It does not
            approve or reject loans and has not been validated for borrowers in any particular country.
          </p>
        </div>
      )}
    </div>
  );
}

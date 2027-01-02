/**
 * Component 1 · Credit risk research results (Home Credit 2024).
 *
 * Mirrors the four results tabs of the Streamlit page
 * (frontend/components/credit_risk_results.py). Every number comes from
 * /api/credit-risk/research, which reads outputs/credit_risk/home_credit_2024.
 */
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  LabelList,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowRight, FileText, Info, ShieldCheck } from "lucide-react";
import { apiGet } from "../api/client";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import DataTable from "../components/DataTable";

const BLUE = "#1769aa";
const ORANGE = "#c2570c";
const INK = "#172b4d";
const GRID = "#e2e8f0";

const TABS = ["Which data helps?", "How reliable is it?", "Is it fair?", "Why? (SHAP)", "Report"] as const;
type Tab = (typeof TABS)[number];

const BORROWERS = {
  thin_file: "Thin-file borrowers",
  with_record: "Borrowers with a bureau record",
} as const;
type Borrower = keyof typeof BORROWERS;

const FEATURE_SETS = {
  "application only": "Main application fields only",
  conventional: "All application details",
  full: "Everything, with all past records",
} as const;
type FeatureSet = keyof typeof FEATURE_SETS;

interface DataTypeRow {
  data_type: string;
  roc_auc: number;
  roc_auc_low: number;
  roc_auc_high: number;
  calibration_error: number;
  wrongly_flagged_points: number;
  thin_file_gap_points: number;
  same_top_10: number;
  stability_change: number;
}

interface Interval {
  difference: number;
  lower: number;
  upper: number;
}

interface Research {
  dataset: Record<string, string>;
  headline: Record<string, number>;
  data_types: Record<string, DataTypeRow[]>;
  reliability: {
    levels: { level: string; borrower_type: string; applicants: number; recorded_difficulty: number; difficulty_rate: number }[];
    cutoff: number;
    test_applicants: number;
    per_thousand: Record<string, number>;
    form_models: { model: string; all: number; thin_file: number; with_record: number }[];
    four_models: Record<string, string | number>[];
    calibration: Record<string, { borrower_type: string; mean_predicted: number; observed_rate: number; applicants: number }[]>;
  };
  fairness: {
    views: Record<string, string>;
    rates: Record<string, { group: string; applicants: number; false_positive_rate: number; true_positive_rate: number }[]>;
    gap_measures: Record<string, string>;
    gap_changes: (Record<string, Interval> & { data_type: string })[];
  };
  explanations: {
    top_features: { feature: string; label: string; type: string; thin_file: number; with_record: number }[];
    type_shares: { type: string; thin_file: number; with_record: number }[];
    stability: Record<string, string | number>[];
  };
  report_markdown: string | null;
}

const CARD = "rounded-3xl border border-sky-100 bg-white p-6 shadow-sm";
const SELECT =
  "rounded-xl border border-sky-200 bg-sky-50/50 px-3 py-2 text-xs font-semibold text-slate-800 focus:border-blue-500 focus:outline-none";

function signed(value: number, digits = 3): string {
  return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;
}

function Choice<T extends string>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: Record<T, string>;
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2" role="radiogroup" aria-label={label}>
      <span className="text-xs font-bold uppercase tracking-wider text-slate-500">{label}</span>
      {(Object.keys(options) as T[]).map((key) => (
        <button
          key={key}
          type="button"
          role="radio"
          aria-checked={value === key}
          onClick={() => onChange(key)}
          className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
            value === key
              ? "bg-blue-700 text-white shadow-sm"
              : "border border-sky-200 bg-white text-slate-700 hover:bg-sky-50"
          }`}
        >
          {options[key]}
        </button>
      ))}
    </div>
  );
}

function Note({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex items-start gap-2.5 rounded-2xl border border-sky-200 bg-sky-50 p-4 text-sm text-slate-800">
      <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
      <div>{children}</div>
    </div>
  );
}

// ----------------------------------------------------------------- Which data helps?

function DataTypesView({ research }: { research: Research }) {
  const [borrower, setBorrower] = useState<Borrower>("thin_file");
  const [design, setDesign] = useState<"add" | "remove">("add");
  const rows = research.data_types[`${borrower}:${design}`] || [];
  const sign = design === "add" ? 1 : -1;
  const best = rows.length
    ? rows.reduce((a, b) => (sign * b.roc_auc > sign * a.roc_auc ? b : a)).data_type
    : "";
  const chart = rows.map((r) => ({
    ...r,
    error: [r.roc_auc - r.roc_auc_low, r.roc_auc_high - r.roc_auc],
  }));
  return (
    <div className="space-y-6">
      <p className="text-sm text-slate-700">
        This is the main research result. Each type of past-record data was <strong>added on its own</strong>{" "}
        to the application details, and the model was trained again. The table shows what changed for each
        of the four checks.
      </p>
      <div className="flex flex-wrap gap-4">
        <Choice label="Show results for" options={BORROWERS} value={borrower} onChange={setBorrower} />
        <Choice
          label="Test"
          options={{ add: "Add one type", remove: "Remove one type" }}
          value={design}
          onChange={setDesign}
        />
      </div>
      <div className={`${CARD} space-y-4`}>
        <p className="text-sm text-slate-800">
          <strong>
            For {BORROWERS[borrower].toLowerCase()}, {best.toLowerCase()}{" "}
            {design === "add" ? "helps prediction most" : "is missed most when removed"}.
          </strong>{" "}
          Changes are against{" "}
          {design === "add" ? "the application details alone." : "the model with everything."}
        </p>
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chart} margin={{ left: 10, right: 10, top: 10, bottom: 10 }}>
              <CartesianGrid vertical={false} stroke={GRID} />
              <XAxis dataKey="data_type" tick={{ fontSize: 11 }} interval={0} />
              <YAxis
                tick={{ fontSize: 11 }}
                tickFormatter={(v: number) => signed(v)}
                label={{ value: "Change in ROC-AUC", angle: -90, position: "insideLeft", fontSize: 11 }}
              />
              <ReferenceLine y={0} stroke="#94a3b8" />
              <Tooltip
                formatter={(_v: number, _n: string, item: any) => [
                  `${signed(item.payload.roc_auc, 4)} (95% interval ${signed(item.payload.roc_auc_low, 4)} to ${signed(item.payload.roc_auc_high, 4)})`,
                  "Change in ROC-AUC",
                ]}
              />
              <Bar dataKey="roc_auc" fill={BLUE} radius={4} barSize={36}>
                <ErrorBar dataKey="error" width={6} stroke={INK} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <DataTable
          rows={rows.map((r) => ({
            "Data type": r.data_type,
            "Prediction (ROC-AUC)": `${signed(r.roc_auc, 4)} (${signed(r.roc_auc_low, 4)} to ${signed(r.roc_auc_high, 4)})`,
            "Calibration error": signed(r.calibration_error, 4),
            "Wrongly flagged (points)": signed(r.wrongly_flagged_points, 1),
            "Thin-file gap (points)": signed(r.thin_file_gap_points, 1),
            "Same top 10 reasons": r.same_top_10.toFixed(2),
            "Stability change": signed(r.stability_change, 2),
          }))}
        />
        <p className="text-xs text-slate-500">
          Prediction: change in ROC-AUC with its 95% interval; higher is better. Calibration error: lower is
          better. Wrongly flagged: change in the share of this group's good borrowers flagged as Higher risk,
          with the same 30% of all applicants flagged. Thin-file gap: change in how much more often thin-file
          borrowers are wrongly flagged than others; lower is fairer. Same top 10 reasons: overlap of the ten
          main SHAP reasons when the model is trained again on other data; 1.0 means identical.
        </p>
      </div>
      {borrower === "thin_file" && (
        <Note>
          Thin-file borrowers have no credit bureau record by definition. For them, adding bureau records only
          tells the model that the record is empty. Most of them also have no record of the other types, so
          there is little for extra data to add.
        </Note>
      )}
    </div>
  );
}

// ----------------------------------------------------------------- How reliable is it?

function ReliabilityView({ research }: { research: Research }) {
  const r = research.reliability;
  const [borrower, setBorrower] = useState<Borrower>("thin_file");
  const [scenario, setScenario] = useState<FeatureSet>("full");
  const levelOrder = ["Lower", "Average", "Higher"];
  const levels = levelOrder.map((level) => {
    const all = r.levels.find((x) => x.level === level && x.borrower_type === "All");
    const thin = r.levels.find((x) => x.level === level && x.borrower_type === "Thin-file");
    return {
      level,
      all: all ? all.difficulty_rate * 100 : 0,
      thin: thin ? thin.difficulty_rate * 100 : 0,
    };
  });
  const p = r.per_thousand;
  const bins = r.calibration[scenario] || [];
  const thinBins = bins.filter((b) => b.borrower_type === "thin-file");
  const recordBins = bins.filter((b) => b.borrower_type === "with bureau record");
  const top = Math.max(0.05, ...bins.map((b) => Math.max(b.mean_predicted, b.observed_rate))) * 1.1;
  return (
    <div className="space-y-6">
      <Note>
        <strong>Short answer:</strong> use it to see which applications need a closer look. It is not accurate
        enough to approve or decline a loan on its own.
      </Note>
      <div className="grid gap-6 lg:grid-cols-2">
        <div className={`${CARD} space-y-3`}>
          <h3 className="text-base font-bold text-slate-900">Higher levels did have more payment difficulty</h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={levels} margin={{ top: 20, right: 10, left: 0, bottom: 10 }}>
                <CartesianGrid vertical={false} stroke={GRID} />
                <XAxis dataKey="level" tick={{ fontSize: 12 }} />
                <YAxis
                  tick={{ fontSize: 11 }}
                  label={{ value: "Had difficulty, per 100", angle: -90, position: "insideLeft", fontSize: 11 }}
                />
                <Tooltip formatter={(v: number) => `${v.toFixed(1)} of every 100`} />
                <Legend />
                <Bar dataKey="all" name="All applicants" fill={BLUE} radius={4}>
                  <LabelList dataKey="all" position="top" formatter={(v: number) => v.toFixed(1)} style={{ fontSize: 11, fill: INK }} />
                </Bar>
                <Bar dataKey="thin" name="Thin-file borrowers" fill={ORANGE} radius={4}>
                  <LabelList dataKey="thin" position="top" formatter={(v: number) => v.toFixed(1)} style={{ fontSize: 11, fill: INK }} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className={`${CARD} space-y-3 text-sm text-slate-800`}>
          <h3 className="text-base font-bold text-slate-900">What happens with 1,000 applicants</h3>
          <ul className="ml-5 list-disc space-y-1">
            <li>
              <strong>{p.difficulty}</strong> have payment difficulty.
            </li>
            <li>
              The model marks <strong>{p.flagged_higher}</strong> as Higher risk.
            </li>
            <li>
              Of those, <strong>{p.higher_with_difficulty}</strong> have difficulty and{" "}
              <strong>{p.higher_without_difficulty}</strong> do not.
            </li>
            <li>
              It misses <strong>{p.missed}</strong> who do have difficulty.
            </li>
          </ul>
          <p className="font-semibold">For you, this means:</p>
          <ul className="ml-5 list-disc space-y-1">
            <li>A Higher result is a reason to check more, not to decline.</li>
            <li>A Lower result still needs your standard checks.</li>
          </ul>
          <p className="text-xs text-slate-500">
            The form's model with past records, on {r.test_applicants.toLocaleString()} applicants from the
            latest weeks, after the weeks it was trained on. Higher risk means an estimate of{" "}
            {(r.cutoff * 100).toFixed(0)}% or more.
          </p>
        </div>
      </div>

      <div className={`${CARD} space-y-3`}>
        <h3 className="text-base font-bold text-slate-900">The form's two models</h3>
        <DataTable
          rows={r.form_models.map((m) => ({
            "Model (ROC-AUC)": m.model,
            "All test applicants": m.all.toFixed(3),
            "Thin-file": m.thin_file.toFixed(3),
            "With bureau record": m.with_record.toFixed(3),
          }))}
        />
        <p className="text-xs text-slate-500">
          The form asks for the main application details and a few past-record inputs. The research model uses
          all 268 features, most of which an officer cannot type in, so it ranks borrowers better.
        </p>
      </div>

      <div className={`${CARD} space-y-3`}>
        <h3 className="text-base font-bold text-slate-900">Four types of model</h3>
        <Choice label="Show results for" options={BORROWERS} value={borrower} onChange={setBorrower} />
        <DataTable
          rows={r.four_models.map((m) => ({
            Model: m.model,
            Features: m.features,
            "ROC-AUC": Number(m[`roc_auc_${borrower}`]).toFixed(3),
            "Brier score": Number(m[`brier_${borrower}`]).toFixed(3),
            "Calibration error": Number(m[`ece_${borrower}`]).toFixed(3),
          }))}
        />
        <p className="text-xs text-slate-500">
          ROC-AUC measures how well a model ranks borrowers by risk: 0.5 is guessing and 1.0 is perfect. Brier
          score and calibration error: lower is better. Every model was trained on weeks 32–52, calibrated on
          weeks 53–60, and tested on the same {r.test_applicants.toLocaleString()} applicants from weeks 61–91.
        </p>
      </div>

      <div className={`${CARD} space-y-3`}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-base font-bold text-slate-900">
            Are the percentages realistic for thin-file borrowers?
          </h3>
          <select value={scenario} onChange={(e) => setScenario(e.target.value as FeatureSet)} className={SELECT}>
            {(Object.keys(FEATURE_SETS) as FeatureSet[]).map((key) => (
              <option key={key} value={key}>
                {FEATURE_SETS[key]}
              </option>
            ))}
          </select>
        </div>
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
              <CartesianGrid stroke={GRID} />
              <XAxis
                type="number"
                dataKey="mean_predicted"
                domain={[0, top]}
                tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`}
                tick={{ fontSize: 11 }}
                label={{ value: "Predicted risk", position: "insideBottom", offset: -10, fontSize: 11 }}
              />
              <YAxis
                type="number"
                domain={[0, top]}
                tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`}
                tick={{ fontSize: 11 }}
                label={{ value: "Actual difficulty rate", angle: -90, position: "insideLeft", fontSize: 11 }}
              />
              <Tooltip
                formatter={(v: number) => `${(v * 100).toFixed(1)}%`}
                labelFormatter={(v: number) => `Predicted ${(Number(v) * 100).toFixed(1)}%`}
              />
              <Legend verticalAlign="top" />
              <Line
                data={[
                  { mean_predicted: 0, observed_rate: 0 },
                  { mean_predicted: top, observed_rate: top },
                ]}
                dataKey="observed_rate"
                name="Perfect prediction"
                stroke="#94a3b8"
                strokeDasharray="5 5"
                dot={false}
                isAnimationActive={false}
              />
              <Line data={thinBins} dataKey="observed_rate" name="Thin-file borrowers" stroke={ORANGE} strokeWidth={2} dot={{ r: 4 }} />
              <Line data={recordBins} dataKey="observed_rate" name="With a bureau record" stroke={BLUE} strokeWidth={2} dot={{ r: 4 }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <p className="text-xs text-slate-500">
          LightGBM. Closer to the dashed line is better. Points with fewer than 100 applicants are hidden.
        </p>
      </div>
    </div>
  );
}

// ----------------------------------------------------------------- Is it fair?

function FairnessView({ research }: { research: Research }) {
  const f = research.fairness;
  const [scenario, setScenario] = useState<FeatureSet>("full");
  const [view, setView] = useState<string>(Object.keys(f.views)[0]);
  const rates = f.rates[`${scenario}:${view}`] || [];
  const ordered = [...rates].sort((a, b) => a.false_positive_rate - b.false_positive_rate);
  const spread = ordered.length ? ordered[ordered.length - 1].false_positive_rate - ordered[0].false_positive_rate : 0;
  const chart = rates.map((r) => ({
    group: r.group,
    wrongly: r.false_positive_rate * 100,
    correctly: r.true_positive_rate * 100,
  }));
  const measures = Object.keys(f.gap_measures);
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap gap-3">
        <select value={scenario} onChange={(e) => setScenario(e.target.value as FeatureSet)} className={SELECT} aria-label="Features">
          {(Object.keys(FEATURE_SETS) as FeatureSet[]).map((key) => (
            <option key={key} value={key}>
              {FEATURE_SETS[key]}
            </option>
          ))}
        </select>
        <select value={view} onChange={(e) => setView(e.target.value)} className={SELECT} aria-label="Compare">
          {Object.entries(f.views).map(([key, label]) => (
            <option key={key} value={key}>
              {label}
            </option>
          ))}
        </select>
      </div>
      <div className={`${CARD} space-y-3`}>
        {ordered.length > 1 && (
          <p className="text-sm text-slate-800">
            Among applicants who had <strong>no</strong> payment difficulty,{" "}
            <strong>{ordered[ordered.length - 1].group}</strong> were wrongly flagged most often and{" "}
            <strong>{ordered[0].group}</strong> least often: a gap of{" "}
            <strong>{(spread * 100).toFixed(0)} percentage points</strong>.
          </p>
        )}
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chart} margin={{ top: 20, right: 10, left: 0, bottom: 10 }}>
              <CartesianGrid vertical={false} stroke={GRID} />
              <XAxis dataKey="group" tick={{ fontSize: 11 }} interval={0} />
              <YAxis
                domain={[0, 100]}
                tickFormatter={(v: number) => `${v}%`}
                tick={{ fontSize: 11 }}
                label={{ value: "Share flagged as Higher risk", angle: -90, position: "insideLeft", fontSize: 11 }}
              />
              <Tooltip formatter={(v: number) => `${v.toFixed(1)}%`} />
              <Legend />
              <Bar dataKey="wrongly" name="Wrongly flagged (had no difficulty)" fill={ORANGE} radius={4}>
                <LabelList dataKey="wrongly" position="top" formatter={(v: number) => `${v.toFixed(0)}%`} style={{ fontSize: 11, fill: INK }} />
              </Bar>
              <Bar dataKey="correctly" name="Correctly flagged (had difficulty)" fill={BLUE} radius={4}>
                <LabelList dataKey="correctly" position="top" formatter={(v: number) => `${v.toFixed(0)}%`} style={{ fontSize: 11, fill: INK }} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p className="text-xs text-slate-500">
          LightGBM, with the same 30% of all applicants flagged as Higher risk. Equal bars of the same colour
          would mean equal treatment. Groups with fewer than 30 applicants with or without difficulty are left
          out.
        </p>
      </div>
      <div className={`${CARD} space-y-3`}>
        <h3 className="text-base font-bold text-slate-900">Does each data type make the gaps bigger or smaller?</h3>
        <DataTable
          rows={f.gap_changes.map((row) => ({
            "Data type added": row.data_type,
            ...Object.fromEntries(
              measures.map((m) => [
                f.gap_measures[m],
                `${signed(row[m].difference, 1)} (${signed(row[m].lower, 1)} to ${signed(row[m].upper, 1)})`,
              ])
            ),
          }))}
        />
        <p className="text-xs text-slate-500">
          Change in the gap in wrongly flagged applicants, in percentage points, with 95% intervals, when one
          data type is added to the application details. For the thin-file column, the gap is thin-file minus
          others: below zero means thin-file borrowers are flagged less often.
        </p>
      </div>
      <Note>
        <strong>For you, this means:</strong> take extra care before declining applicants from a group that is
        wrongly flagged more often. Age and gender are never used to score an applicant, but gaps can still
        appear because other details differ between groups.
      </Note>
    </div>
  );
}

// ----------------------------------------------------------------- Why? (SHAP)

function ExplanationsView({ research }: { research: Research }) {
  const e = research.explanations;
  return (
    <div className="space-y-6">
      <p className="text-sm text-slate-700">
        SHAP values show how much each feature moves a prediction. These results are for the LightGBM model with
        everything. For one applicant, see <strong>Why this result?</strong> after you assess an application.
      </p>
      <div className={`${CARD} space-y-3`}>
        <h3 className="text-base font-bold text-slate-900">The 12 features that matter most</h3>
        <div className="h-[520px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={e.top_features} layout="vertical" margin={{ left: 10, right: 20, top: 10, bottom: 20 }}>
              <CartesianGrid horizontal={false} stroke={GRID} />
              <XAxis
                type="number"
                tick={{ fontSize: 11 }}
                tickFormatter={(v: number) => `${v.toFixed(0)}%`}
                label={{ value: "Share of all SHAP importance (%)", position: "insideBottom", offset: -10, fontSize: 11 }}
              />
              <YAxis type="category" dataKey="label" width={280} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v: number) => `${v.toFixed(1)}% of all SHAP`} />
              <Legend verticalAlign="top" />
              <Bar dataKey="thin_file" name="Thin-file borrowers" fill={ORANGE} radius={4} barSize={10} />
              <Bar dataKey="with_record" name="With a bureau record" fill={BLUE} radius={4} barSize={10} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <div className={`${CARD} space-y-3`}>
          <h3 className="text-base font-bold text-slate-900">Which data types matter most?</h3>
          <DataTable
            rows={e.type_shares.map((r) => ({
              "Data type": r.type,
              "Thin-file borrowers": `${r.thin_file.toFixed(0)}%`,
              "With a bureau record": `${r.with_record.toFixed(0)}%`,
            }))}
          />
          <p className="text-xs text-slate-500">Share of all SHAP importance. Each column adds up to 100%.</p>
        </div>
        <div className={`${CARD} space-y-3`}>
          <h3 className="text-base font-bold text-slate-900">
            Would the same reasons appear if the model were trained again?
          </h3>
          <DataTable
            rows={e.stability.map((r) => ({
              Features: r.features,
              "Thin-file: ranking": Number(r.thin_file_ranking).toFixed(2),
              "Thin-file: top 10": Number(r.thin_file_top_10).toFixed(2),
              "Others: ranking": Number(r.with_record_ranking).toFixed(2),
              "Others: top 10": Number(r.with_record_top_10).toFixed(2),
            }))}
          />
          <p className="text-xs text-slate-500">
            Average agreement between five models, each trained on a different 70% of the training data,
            explained on the same 1,000 thin-file and 1,000 other applicants. 1.0 means identical. SHAP shows
            what the model used; it does not prove what causes a person to miss payments.
          </p>
        </div>
      </div>
    </div>
  );
}

// ----------------------------------------------------------------- Page

export default function CreditRiskPage() {
  const [activeTab, setActiveTab] = useState<Tab>(TABS[0]);
  const [research, setResearch] = useState<Research | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiGet<Research>("/api/credit-risk/research")
      .then(setResearch)
      .catch((e) => setError(e.message));
  }, []);

  const h = research?.headline;
  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      <PageHeader
        eyebrow="Component 01 · Credit Risk Research"
        title="Behavioural Data for Thin-File Borrowers"
        subtitle="Five types of past-record data, tested one at a time, with prediction, calibration, fairness and SHAP stability measured separately for borrowers with no credit bureau record."
        actions={
          <Link
            to="/applicant-assessment"
            className="inline-flex items-center gap-1.5 rounded-xl bg-sky-400 px-4 py-2.5 text-xs font-bold text-slate-950 shadow-sm hover:bg-sky-300"
          >
            Assess an applicant
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        }
      />

      {research && (
        <div className="rounded-2xl border border-sky-100 bg-white p-4 text-xs text-slate-600 shadow-sm">
          <strong className="text-slate-900">{research.dataset.name}.</strong> {research.dataset.label}.{" "}
          {research.dataset.split} {research.dataset.thin_file} {research.dataset.limitations}
        </div>
      )}

      {h && (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Test applicants"
            value={h.test_applicants.toLocaleString()}
            subtext={`${h.thin_file_applicants.toLocaleString()} thin-file, ${h.thin_file_difficulty} with difficulty`}
            tone="blue"
            icon={<ShieldCheck className="h-4 w-4" />}
          />
          <MetricCard
            label="ROC-AUC, everything"
            value={h.full_roc_auc.toFixed(3)}
            subtext="LightGBM, all test applicants"
            tone="sky"
          />
          <MetricCard
            label="Gain for thin-file borrowers"
            value={signed(h.full_roc_auc_thin_file - h.conventional_roc_auc_thin_file)}
            subtext={`${h.conventional_roc_auc_thin_file.toFixed(3)} → ${h.full_roc_auc_thin_file.toFixed(3)}`}
            tone="amber"
          />
          <MetricCard
            label="Gain with a bureau record"
            value={signed(h.full_roc_auc_with_record - h.conventional_roc_auc_with_record)}
            subtext={`${h.conventional_roc_auc_with_record.toFixed(3)} → ${h.full_roc_auc_with_record.toFixed(3)}`}
            tone="emerald"
          />
        </div>
      )}

      <div className="flex flex-wrap gap-2">
        {TABS.map((tab) => (
          <button
            key={tab}
            type="button"
            onClick={() => setActiveTab(tab)}
            className={`rounded-xl px-4 py-2 text-xs font-semibold transition ${
              activeTab === tab
                ? "bg-gradient-to-r from-blue-700 to-sky-500 text-white shadow-sm"
                : "border border-sky-200 bg-white text-slate-700 hover:bg-sky-50"
            }`}
          >
            {tab}
          </button>
        ))}
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">{error}</div>
      )}
      {!research && !error && (
        <div className="rounded-2xl border border-sky-100 bg-white p-8 text-center text-sm text-slate-500">
          Loading the saved results…
        </div>
      )}

      {research && activeTab === "Which data helps?" && <DataTypesView research={research} />}
      {research && activeTab === "How reliable is it?" && <ReliabilityView research={research} />}
      {research && activeTab === "Is it fair?" && <FairnessView research={research} />}
      {research && activeTab === "Why? (SHAP)" && <ExplanationsView research={research} />}
      {research && activeTab === "Report" && (
        <div className={`${CARD} space-y-3`}>
          <div className="flex items-center gap-2">
            <FileText className="h-4 w-4 text-blue-600" />
            <h3 className="text-base font-bold text-slate-900">Credit Risk Final Research Report</h3>
          </div>
          <pre className="whitespace-pre-wrap font-sans text-xs leading-relaxed text-slate-700">
            {research.report_markdown || "Research report not found."}
          </pre>
        </div>
      )}

      <p className="text-xs text-slate-500">
        Research prototype trained on public Home Credit data from one consumer lender. It does not approve or
        reject loans and has not been validated for borrowers in any particular country.
      </p>
    </div>
  );
}

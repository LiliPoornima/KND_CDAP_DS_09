import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend,
} from "recharts";
import { ArrowRight, FileText, ShieldCheck } from "lucide-react";
import { apiGet } from "../api/client";
import PageHeader from "../components/PageHeader";
import MetricCard from "../components/MetricCard";
import DataTable from "../components/DataTable";

const DATASET_KEYS = [
  { key: "give_me_some_credit", label: "Give Me Some Credit" },
  { key: "credit_card_default", label: "Taiwan credit-card default" },
  { key: "home_credit", label: "Home Credit" },
];

const TABS = [
  "Performance & Calibration",
  "Fairness Audit",
  "Explainability",
  "Feature Ablation",
  "Reproducibility & Report",
] as const;

export default function CreditRiskPage() {
  const [datasetKey, setDatasetKey] = useState("home_credit");
  const [activeTab, setActiveTab] = useState<(typeof TABS)[number]>("Performance & Calibration");
  const [data, setData] = useState<any | null>(null);
  const [loading, setLoading] = useState(false);
  const [calModel, setCalModel] = useState<"logistic_regression" | "random_forest">("random_forest");
  const [fairnessKey, setFairnessKey] = useState<string>("");

  useEffect(() => {
    setLoading(true);
    apiGet<any>(`/api/credit-risk/dataset/${datasetKey}`)
      .then((res) => {
        setData(res);
        const fKeys = Object.keys(res.fairness || {});
        if (fKeys.length > 0) setFairnessKey(fKeys[0]);
      })
      .finally(() => setLoading(false));
  }, [datasetKey]);

  const comparison: any[] = data?.model_comparison || [];
  const topRow =
    comparison.length > 0
      ? [...comparison].sort((a, b) => (b["Test F1-score"] || 0) - (a["Test F1-score"] || 0))[0]
      : null;

  const calBins = data?.performance?.calibration_bins?.[calModel] || [];
  const globalShap = (data?.explainability?.global_shap || []).slice(0, 15);
  const ablationSummary = data?.ablation?.summary || [];

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      <PageHeader
        eyebrow="Component 01 · Credit Risk & Fairness Research"
        title="Credit Risk Model & Fairness Benchmarks"
        subtitle={
          data?.dataset?.label
            ? `${data.dataset.name}: ${data.dataset.label}`
            : "Saved model comparisons, calibration reliability, subgroup fairness, SHAP stability, and feature ablations."
        }
        actions={
          <Link
            to="/applicant-assessment"
            className="inline-flex items-center gap-1.5 rounded-xl bg-sky-400 px-4 py-2.5 text-xs font-bold text-slate-950 shadow-sm hover:bg-sky-300"
          >
            Thin-File Applicant Screening
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        }
      />

      {/* Dataset Selector & Top KPIs */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-sky-100 bg-white p-4 shadow-sm">
        <div className="flex items-center gap-3">
          <label className="text-xs font-bold uppercase tracking-wider text-slate-500">
            Research Dataset
          </label>
          <select
            value={datasetKey}
            onChange={(e) => setDatasetKey(e.target.value)}
            className="rounded-xl border border-sky-200 bg-sky-50/50 px-3.5 py-2 text-sm font-semibold text-slate-800 focus:border-blue-500 focus:outline-none"
          >
            {DATASET_KEYS.map((d) => (
              <option key={d.key} value={d.key}>
                {d.label}
              </option>
            ))}
          </select>
        </div>
        {data?.dataset?.limitations && (
          <p className="text-xs text-slate-500 max-w-xl">{data.dataset.limitations}</p>
        )}
      </div>

      {topRow && (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Top Test F1-Score"
            value={Number(topRow["Test F1-score"] || 0).toFixed(4)}
            subtext={topRow.Model || topRow.model}
            tone="blue"
            icon={<ShieldCheck className="h-4 w-4" />}
          />
          <MetricCard
            label="Test ROC-AUC"
            value={Number(topRow["Test ROC-AUC"] || 0).toFixed(4)}
            tone="sky"
          />
          <MetricCard
            label="Test PR-AUC"
            value={Number(topRow["Test PR-AUC"] || 0).toFixed(4)}
            tone="blue"
          />
          <MetricCard
            label="Validation Threshold"
            value={
              topRow["Validation threshold"] !== undefined
                ? Number(topRow["Validation threshold"]).toFixed(3)
                : "—"
            }
            tone="sky"
          />
        </div>
      )}

      {/* Tabs */}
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

      {loading && (
        <div className="rounded-2xl border border-sky-100 bg-white p-8 text-center text-sm text-slate-500">
          Loading saved benchmark artifacts...
        </div>
      )}

      {!loading && data && activeTab === "Performance & Calibration" && (
        <div className="space-y-6">
          <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
            <h3 className="text-base font-bold text-slate-900">Held-Out Model Comparison</h3>
            <DataTable rows={comparison} />
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-base font-bold text-slate-900">Calibration Reliability Curve</h3>
                <select
                  value={calModel}
                  onChange={(e) => setCalModel(e.target.value as any)}
                  className="rounded-lg border border-sky-200 bg-sky-50 px-2.5 py-1 text-xs font-semibold"
                >
                  <option value="random_forest">Random Forest</option>
                  <option value="logistic_regression">Logistic Regression</option>
                </select>
              </div>
              {calBins.length > 0 ? (
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={calBins}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="mean_predicted_probability" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Line
                        type="monotone"
                        dataKey="observed_event_rate"
                        name="Observed Rate"
                        stroke="#1d4ed8"
                        strokeWidth={2.5}
                      />
                      <Line
                        type="monotone"
                        dataKey="mean_predicted_probability"
                        name="Ideal Diagonal"
                        stroke="#38bdf8"
                        strokeDasharray="4 4"
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="text-sm text-slate-500">No calibration bins saved for this model.</p>
              )}
            </div>

            <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
              <h3 className="text-base font-bold text-slate-900">
                Paired Model Comparison Confidence Intervals
              </h3>
              <DataTable rows={data.performance?.paired_comparison_ci || []} />
            </div>
          </div>
        </div>
      )}

      {!loading && data && activeTab === "Fairness Audit" && (
        <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="text-base font-bold text-slate-900">Subgroup Fairness &amp; Gap Intervals</h3>
            <select
              value={fairnessKey}
              onChange={(e) => setFairnessKey(e.target.value)}
              className="rounded-xl border border-sky-200 bg-sky-50 px-3 py-2 text-xs font-semibold"
            >
              {Object.keys(data.fairness || {}).map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </div>
          <DataTable rows={data.fairness?.[fairnessKey] || []} />
        </div>
      )}

      {!loading && data && activeTab === "Explainability" && (
        <div className="space-y-6">
          <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
            <h3 className="text-base font-bold text-slate-900">
              Global Random Forest SHAP Importance (Top 15)
            </h3>
            {globalShap.length > 0 ? (
              <div className="h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={globalShap} layout="vertical" margin={{ left: 110, right: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis
                      type="category"
                      dataKey={Object.keys(globalShap[0])[0]}
                      width={150}
                      tick={{ fontSize: 11 }}
                    />
                    <Tooltip />
                    <Bar
                      dataKey={Object.keys(globalShap[0])[1]}
                      fill="#0284c7"
                      radius={[0, 4, 4, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p className="text-sm text-slate-500">Global SHAP file not available.</p>
            )}
          </div>
          <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
            <h3 className="text-base font-bold text-slate-900">Explanation Stability Pairwise</h3>
            <DataTable rows={data.explainability?.stability_pairwise || []} />
          </div>
        </div>
      )}

      {!loading && data && activeTab === "Feature Ablation" && (
        <div className="space-y-6">
          <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
            <h3 className="text-base font-bold text-slate-900">Feature Ablation Summary</h3>
            <DataTable rows={ablationSummary} />
          </div>
          <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
            <h3 className="text-base font-bold text-slate-900">
              Paired Uncertainty in Feature Ablations
            </h3>
            <DataTable rows={data.ablation?.paired_ci || []} />
          </div>
        </div>
      )}

      {!loading && data && activeTab === "Reproducibility & Report" && (
        <div className="space-y-6">
          {data.manifest && (
            <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
              <h3 className="text-base font-bold text-slate-900">Run Reproducibility Manifest</h3>
              <pre className="max-h-72 overflow-auto rounded-2xl bg-slate-900 p-4 text-xs text-sky-200">
                {JSON.stringify(data.manifest, null, 2)}
              </pre>
            </div>
          )}
          <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-3">
            <div className="flex items-center gap-2">
              <FileText className="h-4 w-4 text-blue-600" />
              <h3 className="text-base font-bold text-slate-900">Credit Risk Final Research Report</h3>
            </div>
            <pre className="whitespace-pre-wrap text-xs leading-relaxed text-slate-700 font-sans">
              {data.report_markdown || "Research report not found."}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}

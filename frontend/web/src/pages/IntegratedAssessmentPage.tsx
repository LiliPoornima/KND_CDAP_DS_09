import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ClipboardCheck,
  FileText,
  GitCompare,
  History,
  Layers,
  Printer,
  ShieldCheck,
  Smartphone,
  Wallet,
} from "lucide-react";
import { apiDownload } from "../api/client";
import { useAuth } from "../context/AuthContext";
import { OfficerDecisionRecord, useLoanCase } from "../context/LoanCaseContext";
import PageHeader from "../components/PageHeader";
import {
  formatCurrencyAmount,
  formatOfficerDate,
  loadOfficerPreferences,
} from "../utils/officerSettings";

interface CrossFinding {
  priority: "High" | "Medium" | "Supporting";
  source: string;
  title: string;
  detail: string;
}

interface ReportVersionEntry {
  version: string;
  savedAt: string;
  officer: string;
  decision: string;
  completedCount: number;
}

const REVIEWS_STORAGE_KEY = "finsight_integrated_reviews_v1";
const VERSIONS_STORAGE_KEY = "finsight_integrated_versions_v1";

export default function IntegratedAssessmentPage() {
  const { user } = useAuth();
  const { loanCase, casesList, selectCase, saveOfficerDecision } = useLoanCase();
  const prefs = loadOfficerPreferences();

  const [reviewed, setReviewed] = useState<{ cr: boolean; fi: boolean; fc: boolean }>({
    cr: false,
    fi: false,
    fc: false,
  });
  const [compareRef, setCompareRef] = useState<string>("");
  const [exportingPdf, setExportingPdf] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  // Loan Affordability & What-If inputs (pre-filled from C1 if available)
  const [loanAmt, setLoanAmt] = useState<number>(
    loanCase.creditRisk?.requestedCredit || 2000000
  );
  const [ratePct, setRatePct] = useState<number>(11.5);
  const [tenureYrs, setTenureYrs] = useState<number>(5);
  const [existingDebt, setExistingDebt] = useState<number>(25000);
  const [monthlyExpenses, setMonthlyExpenses] = useState<number>(75000);
  const monthlyIncome = loanCase.creditRisk?.income
    ? Math.round(loanCase.creditRisk.income / 12)
    : 250000;

  // Officer Review & Decision
  const [officerObs, setOfficerObs] = useState("");
  const [docFindings, setDocFindings] = useState("");
  const [decisionChoice, setDecisionChoice] = useState<string>(
    loanCase.officerDecision?.status || "Pending"
  );
  const [decisionReason, setDecisionReason] = useState("");
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const [versions, setVersions] = useState<ReportVersionEntry[]>([]);

  useEffect(() => {
    if (loanCase.creditRisk?.requestedCredit) {
      setLoanAmt(loanCase.creditRisk.requestedCredit);
    }
    setDecisionChoice(loanCase.officerDecision?.status || "Pending");
    try {
      const rRaw = localStorage.getItem(REVIEWS_STORAGE_KEY);
      if (rRaw) {
        const rMap = JSON.parse(rRaw);
        setReviewed(rMap[loanCase.applicantReference] || { cr: false, fi: false, fc: false });
      }
      const vRaw = localStorage.getItem(VERSIONS_STORAGE_KEY);
      if (vRaw) {
        const vMap = JSON.parse(vRaw);
        setVersions(vMap[loanCase.applicantReference] || []);
      } else {
        setVersions([]);
      }
    } catch {
      // ignore
    }
  }, [loanCase.applicantReference, loanCase.creditRisk, loanCase.officerDecision]);

  function toggleReviewed(key: "cr" | "fi" | "fc") {
    setReviewed((prev) => {
      const next = { ...prev, [key]: !prev[key] };
      try {
        const raw = localStorage.getItem(REVIEWS_STORAGE_KEY);
        const map = raw ? JSON.parse(raw) : {};
        map[loanCase.applicantReference] = next;
        localStorage.setItem(REVIEWS_STORAGE_KEY, JSON.stringify(map));
      } catch {
        // ignore
      }
      return next;
    });
  }

  const cr = loanCase.creditRisk;
  const fi = loanCase.financialInclusion;
  const fc = loanCase.financialWellbeing;
  const completedCount = [cr, fi, fc].filter(Boolean).length;

  const activeCaseMeta = casesList.find(
    (c) => c.applicant_reference === loanCase.applicantReference
  );
  const compareCase = casesList.find((c) => c.applicant_reference === compareRef);

  // Affordability calculation
  const affordability = useMemo(() => {
    const months = Math.max(1, tenureYrs * 12);
    const r = ratePct / 100 / 12;
    const emi =
      r === 0
        ? loanAmt / months
        : (loanAmt * r * Math.pow(1 + r, months)) / (Math.pow(1 + r, months) - 1);
    const totalRepayment = emi * months;
    const totalInterest = Math.max(0, totalRepayment - loanAmt);
    const dti = monthlyIncome > 0 ? ((existingDebt + emi) / monthlyIncome) * 100 : 0;
    const disposable = monthlyIncome - monthlyExpenses - existingDebt - emi;
    return { emi, totalRepayment, totalInterest, dti, disposable };
  }, [loanAmt, ratePct, tenureYrs, existingDebt, monthlyExpenses, monthlyIncome]);

  // Cross-Component Intelligence
  const crossFindings = useMemo<CrossFinding[]>(() => {
    const list: CrossFinding[] = [];
    if (cr) {
      const isHigh = /high/i.test(cr.riskCategory);
      list.push({
        priority: isHigh ? "High" : "Supporting",
        source: "Component 01 · Credit Risk",
        title: `${cr.riskCategory} (${(cr.probability * 100).toFixed(1)}% Default Prob)`,
        detail:
          cr.affordabilityConcerns.length > 0
            ? `Concerns: ${cr.affordabilityConcerns.join("; ")}`
            : `Within threshold (${(cr.threshold * 100).toFixed(1)}%).`,
      });
    }
    if (fi) {
      list.push({
        priority: fi.suggestedActionsCount > 2 ? "Medium" : "Supporting",
        source: "Component 02 · Financial Inclusion",
        title: `Segment: ${fi.profileName} (Cluster ${fi.clusterId})`,
        detail: `${fi.suggestedActionsCount} inclusion support action(s) identified across 5 digital/access dimensions.`,
      });
    }
    if (fc) {
      list.push({
        priority: fc.predictedClass === "Low" || fc.gapCount >= 2 ? "High" : "Supporting",
        source: "Component 03 · Financial Well-being",
        title: `${fc.predictedClass} Well-being (${(fc.confidence * 100).toFixed(1)}% confidence)`,
        detail: `${fc.strengthCount} strength(s) and ${fc.gapCount} capability improvement area(s) detected.`,
      });
    }
    // Cross-component consistency rules
    if (cr && fc && /low/i.test(cr.riskCategory) && fc.predictedClass === "Low") {
      list.push({
        priority: "High",
        source: "Cross-Component Consistency",
        title: "Low Credit Risk vs. Low Financial Well-being",
        detail:
          "Applicant passes initial credit screening, but low financial well-being/resilience suggests verifying emergency buffers before approval.",
      });
    }
    if (cr && fi && /high|moderate/i.test(cr.riskCategory) && fi.suggestedActionsCount <= 1) {
      list.push({
        priority: "Medium",
        source: "Cross-Component Context",
        title: "Elevated Credit Risk Offset by Strong Digital Inclusion",
        detail:
          "Strong digital/financial access provides supporting behavioral context; consider adjusted loan tenure or smaller installment.",
      });
    }
    if (affordability.dti >= 40 || affordability.disposable < 0) {
      list.push({
        priority: "High",
        source: "Loan Affordability Policy",
        title: `Repayment Strain (DTI ${affordability.dti.toFixed(1)}%)`,
        detail:
          "Estimated installment exceeds 40% DTI policy guideline or leaves negative disposable income. Adjust terms or request co-applicant.",
      });
    }
    return list;
  }, [cr, fi, fc, affordability]);

  const fiChartData = useMemo(() => {
    if (!fi?.dimensionScores) return [];
    return Object.entries(fi.dimensionScores).map(([k, v]) => ({
      dimension: k.replace(/_/g, " "),
      score: v === null || v === undefined ? 0 : Number(v),
    }));
  }, [fi]);

  async function handleExportPdf() {
    setExportError(null);
    setExportingPdf(true);
    try {
      await apiDownload(
        "/api/integrated/export/pdf",
        {
          applicant_reference: loanCase.applicantReference,
          applicant_name: activeCaseMeta?.applicant_name || null,
          officer_name: user?.fullName || user?.officerId || "Bank Officer",
          credit_risk: cr,
          financial_inclusion: fi,
          financial_wellbeing: fc,
          affordability: {
            monthlyInstallment: formatCurrencyAmount(
              Math.round(affordability.emi),
              prefs.currencyFormat
            ),
            totalRepayment: formatCurrencyAmount(
              Math.round(affordability.totalRepayment),
              prefs.currencyFormat
            ),
            dtiPercent: affordability.dti.toFixed(1),
            disposableIncome: formatCurrencyAmount(
              Math.round(affordability.disposable),
              prefs.currencyFormat
            ),
          },
          cross_findings: crossFindings,
          officer_observations: officerObs,
          document_findings: docFindings,
          decision_status: decisionChoice,
          decision_reason: decisionReason,
        },
        `Integrated_Loan_Assessment_${loanCase.applicantReference}.pdf`
      );
    } catch (err: any) {
      setExportError(err.message || "Failed to generate Integrated PDF.");
    } finally {
      setExportingPdf(false);
    }
  }

  function handleSaveVersionSnapshot() {
    const nextVer = `v1.${versions.length}`;
    const entry: ReportVersionEntry = {
      version: nextVer,
      savedAt: new Date().toISOString(),
      officer: user?.fullName || user?.officerId || "Bank Officer",
      decision: decisionChoice,
      completedCount,
    };
    const nextList = [entry, ...versions];
    setVersions(nextList);
    try {
      const raw = localStorage.getItem(VERSIONS_STORAGE_KEY);
      const map = raw ? JSON.parse(raw) : {};
      map[loanCase.applicantReference] = nextList;
      localStorage.setItem(VERSIONS_STORAGE_KEY, JSON.stringify(map));
    } catch {
      // ignore
    }
    setSavedMsg(`Saved integrated report snapshot ${nextVer}.`);
    setTimeout(() => setSavedMsg(null), 3000);
  }

  async function handleSaveDecision(e: React.FormEvent) {
    e.preventDefault();
    const mappedStatus: OfficerDecisionRecord["status"] =
      decisionChoice === "Approve"
        ? "Approve"
        : decisionChoice === "Approve with Adjusted Terms"
        ? "Approve with Adjusted Terms"
        : decisionChoice === "Decline"
        ? "Decline"
        : "Pending";
    const fullNotes = [
      `Action: ${decisionChoice}`,
      decisionReason ? `Reason: ${decisionReason}` : null,
      officerObs ? `Observations: ${officerObs}` : null,
      docFindings ? `Evidence: ${docFindings}` : null,
    ]
      .filter(Boolean)
      .join(" | ");
    await saveOfficerDecision(mappedStatus, fullNotes);
    setSavedMsg(`Decision (${decisionChoice}) recorded for ${loanCase.applicantReference}.`);
    setTimeout(() => setSavedMsg(null), 3500);
  }

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      <div className="print:hidden">
        <PageHeader
          eyebrow="Unified AI Decision Support · Components 01 + 02 + 03"
          title={`Integrated Loan Assessment (${loanCase.applicantReference})`}
          subtitle="Unified view combining Credit Risk, Financial Inclusion, Financial Well-being, Loan Affordability, and Cross-Component Intelligence for human-led underwriting."
        />
      </div>

      {/* Top Action & Completion Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-sky-200 bg-white p-4 shadow-sm print:hidden">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-xs font-bold text-blue-800">
            <Layers className="h-3.5 w-3.5" />
            {completedCount} / 3 Assessments Completed
          </span>
          {casesList.length > 0 && (
            <select
              value={loanCase.applicantReference}
              onChange={(e) => selectCase(e.target.value)}
              className="rounded-xl border border-sky-200 bg-sky-50/50 px-3 py-1.5 text-xs font-semibold text-slate-800"
            >
              {casesList.map((c) => (
                <option key={c.case_id} value={c.applicant_reference}>
                  {c.applicant_reference} {c.applicant_name ? `· ${c.applicant_name}` : ""} ({c.status})
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleSaveVersionSnapshot}
            className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-sky-50"
          >
            <History className="h-3.5 w-3.5" />
            Save Version
          </button>
          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-sky-50 px-3 py-2 text-xs font-semibold text-blue-800 hover:bg-sky-100"
          >
            <Printer className="h-3.5 w-3.5" />
            Print Report
          </button>
          <button
            type="button"
            disabled={exportingPdf}
            onClick={handleExportPdf}
            className="inline-flex items-center gap-1.5 rounded-xl bg-blue-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-800 disabled:opacity-60"
          >
            <FileText className="h-3.5 w-3.5" />
            {exportingPdf ? "Generating PDF..." : "Download Integrated PDF"}
          </button>
        </div>
      </div>

      {exportError && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
          {exportError}
        </div>
      )}
      {savedMsg && (
        <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-xs font-semibold text-emerald-800">
          {savedMsg}
        </div>
      )}

      {/* 1. Three Independent Components Side-by-Side */}
      <div className="grid gap-5 lg:grid-cols-3">
        {/* Component 01 */}
        <section className="rounded-2xl border border-sky-200 bg-white p-5 shadow-sm flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-blue-800">
                <ShieldCheck className="h-4 w-4 text-blue-700" />
                Component 01 · Credit Risk
              </span>
              <span
                className={`rounded-full px-2.5 py-0.5 text-[10px] font-bold ${
                  cr ? "bg-emerald-100 text-emerald-800" : "bg-amber-100 text-amber-800"
                }`}
              >
                {cr ? "Completed" : "Incomplete"}
              </span>
            </div>
            {cr ? (
              <div className="space-y-2 text-xs text-slate-700">
                <div className="text-lg font-extrabold text-slate-900">{cr.riskCategory}</div>
                <div>
                  Default Probability:{" "}
                  <strong>{(cr.probability * 100).toFixed(1)}%</strong> (Threshold{" "}
                  {(cr.threshold * 100).toFixed(1)}%)
                </div>
                <div>
                  Recommendation: <strong>{cr.recommendation}</strong>
                </div>
                <div>
                  Requested:{" "}
                  <strong>{formatCurrencyAmount(cr.requestedCredit, prefs.currencyFormat)}</strong> ·
                  Income: <strong>{formatCurrencyAmount(cr.income, prefs.currencyFormat)}</strong>
                </div>
                {cr.affordabilityConcerns.length > 0 && (
                  <div className="rounded-lg bg-amber-50 p-2 text-[11px] text-amber-900">
                    <strong>Concerns:</strong> {cr.affordabilityConcerns.join("; ")}
                  </div>
                )}
              </div>
            ) : (
              <p className="text-xs text-slate-500">
                Step 1 screening has not been run for {loanCase.applicantReference}.
              </p>
            )}
          </div>
          <div className="flex items-center justify-between border-t border-sky-100 pt-3 text-xs print:hidden">
            <label className="flex items-center gap-1.5 font-semibold text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={reviewed.cr}
                onChange={() => toggleReviewed("cr")}
                className="h-3.5 w-3.5 rounded border-sky-300 text-blue-700"
              />
              Mark Reviewed
            </label>
            <Link
              to="/applicant-assessment?flow=assessment"
              className="inline-flex items-center gap-1 font-bold text-blue-700 hover:underline"
            >
              {cr ? "Reassess / Details" : "Run Step 1"}
              <ArrowRight className="h-3 w-3" />
            </Link>
          </div>
        </section>

        {/* Component 02 */}
        <section className="rounded-2xl border border-sky-200 bg-white p-5 shadow-sm flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-blue-800">
                <Smartphone className="h-4 w-4 text-sky-600" />
                Component 02 · Inclusion
              </span>
              <span
                className={`rounded-full px-2.5 py-0.5 text-[10px] font-bold ${
                  fi ? "bg-emerald-100 text-emerald-800" : "bg-amber-100 text-amber-800"
                }`}
              >
                {fi ? "Completed" : "Incomplete"}
              </span>
            </div>
            {fi ? (
              <div className="space-y-2 text-xs text-slate-700">
                <div className="text-lg font-extrabold text-slate-900">{fi.profileName}</div>
                <div>
                  Cluster: <strong>{fi.clusterId}</strong> · Suggested Actions:{" "}
                  <strong>{fi.suggestedActionsCount}</strong>
                </div>
                {fiChartData.length > 0 && (
                  <div className="h-32 w-full pt-1">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={fiChartData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="dimension" tick={{ fontSize: 9 }} />
                        <YAxis tick={{ fontSize: 9 }} />
                        <Tooltip />
                        <Bar dataKey="score" fill="#0284c7" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </div>
            ) : (
              <p className="text-xs text-slate-500">
                Step 2 Financial Inclusion profile has not been completed yet.
              </p>
            )}
          </div>
          <div className="flex items-center justify-between border-t border-sky-100 pt-3 text-xs print:hidden">
            <label className="flex items-center gap-1.5 font-semibold text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={reviewed.fi}
                onChange={() => toggleReviewed("fi")}
                className="h-3.5 w-3.5 rounded border-sky-300 text-blue-700"
              />
              Mark Reviewed
            </label>
            <Link
              to="/financial-inclusion?flow=assessment"
              className="inline-flex items-center gap-1 font-bold text-blue-700 hover:underline"
            >
              {fi ? "Reassess / Details" : "Run Step 2"}
              <ArrowRight className="h-3 w-3" />
            </Link>
          </div>
        </section>

        {/* Component 03 */}
        <section className="rounded-2xl border border-sky-200 bg-white p-5 shadow-sm flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-blue-800">
                <Wallet className="h-4 w-4 text-emerald-600" />
                Component 03 · Well-being
              </span>
              <span
                className={`rounded-full px-2.5 py-0.5 text-[10px] font-bold ${
                  fc ? "bg-emerald-100 text-emerald-800" : "bg-amber-100 text-amber-800"
                }`}
              >
                {fc ? "Completed" : "Incomplete"}
              </span>
            </div>
            {fc ? (
              <div className="space-y-2 text-xs text-slate-700">
                <div className="text-lg font-extrabold text-slate-900">
                  {fc.predictedClass} Well-being Band
                </div>
                <div>
                  Confidence: <strong>{(fc.confidence * 100).toFixed(1)}%</strong> · Strengths:{" "}
                  <strong>{fc.strengthCount}</strong> · Gaps: <strong>{fc.gapCount}</strong>
                </div>
                {fc.topQuestions.length > 0 && (
                  <div className="rounded-lg bg-sky-50 p-2 text-[11px] text-slate-700 space-y-1">
                    <div className="font-bold text-blue-800">Top Follow-up Questions:</div>
                    <ul className="list-disc pl-4 space-y-0.5">
                      {fc.topQuestions.map((q, i) => (
                        <li key={i}>{q}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            ) : (
              <p className="text-xs text-slate-500">
                Step 3 Financial Well-being assessment has not been completed yet.
              </p>
            )}
          </div>
          <div className="flex items-center justify-between border-t border-sky-100 pt-3 text-xs print:hidden">
            <label className="flex items-center gap-1.5 font-semibold text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={reviewed.fc}
                onChange={() => toggleReviewed("fc")}
                className="h-3.5 w-3.5 rounded border-sky-300 text-blue-700"
              />
              Mark Reviewed
            </label>
            <Link
              to="/financial-wellbeing?flow=assessment"
              className="inline-flex items-center gap-1 font-bold text-blue-700 hover:underline"
            >
              {fc ? "Reassess / Details" : "Run Step 3"}
              <ArrowRight className="h-3 w-3" />
            </Link>
          </div>
        </section>
      </div>

      {/* 2. Cross-Component Intelligence & Loan Affordability */}
      <div className="grid gap-6 lg:grid-cols-12">
        <section className="rounded-2xl border border-sky-200 bg-white p-6 shadow-sm lg:col-span-7 space-y-4">
          <h3 className="text-base font-bold text-slate-900">
            Cross-Component Intelligence &amp; Priority Findings
          </h3>
          {crossFindings.length === 0 ? (
            <p className="text-xs text-slate-500">
              Complete at least one component assessment to generate cross-component insights.
            </p>
          ) : (
            <div className="space-y-2.5">
              {crossFindings.map((f, idx) => (
                <div
                  key={idx}
                  className="rounded-xl border border-sky-100 bg-sky-50/40 p-3.5 text-xs space-y-1"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-bold text-slate-900">{f.title}</span>
                    <div className="flex items-center gap-1.5">
                      <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-semibold text-blue-800 border border-sky-200">
                        {f.source}
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                          f.priority === "High"
                            ? "bg-rose-100 text-rose-700"
                            : f.priority === "Medium"
                            ? "bg-amber-100 text-amber-800"
                            : "bg-emerald-100 text-emerald-800"
                        }`}
                      >
                        {f.priority}
                      </span>
                    </div>
                  </div>
                  <p className="text-slate-600">{f.detail}</p>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Loan Affordability & Repayment Assessment */}
        <section className="rounded-2xl border border-sky-200 bg-white p-6 shadow-sm lg:col-span-5 space-y-4">
          <h3 className="text-base font-bold text-slate-900">
            Loan Affordability &amp; Repayment Check
          </h3>
          <div className="grid grid-cols-2 gap-2.5 text-xs">
            <label className="space-y-1">
              <span className="font-semibold text-slate-600">Loan Amount</span>
              <input
                type="number"
                value={loanAmt}
                onChange={(e) => setLoanAmt(Math.max(0, Number(e.target.value) || 0))}
                className="w-full rounded-lg border border-sky-200 px-2.5 py-1.5 font-bold"
              />
            </label>
            <label className="space-y-1">
              <span className="font-semibold text-slate-600">Interest Rate (%)</span>
              <input
                type="number"
                step={0.1}
                value={ratePct}
                onChange={(e) => setRatePct(Math.max(0, Number(e.target.value) || 0))}
                className="w-full rounded-lg border border-sky-200 px-2.5 py-1.5 font-bold"
              />
            </label>
            <label className="space-y-1">
              <span className="font-semibold text-slate-600">Tenure (Years)</span>
              <input
                type="number"
                min={1}
                value={tenureYrs}
                onChange={(e) => setTenureYrs(Math.max(1, Number(e.target.value) || 1))}
                className="w-full rounded-lg border border-sky-200 px-2.5 py-1.5 font-bold"
              />
            </label>
            <label className="space-y-1">
              <span className="font-semibold text-slate-600">Existing Debt / Mo</span>
              <input
                type="number"
                value={existingDebt}
                onChange={(e) => setExistingDebt(Math.max(0, Number(e.target.value) || 0))}
                className="w-full rounded-lg border border-sky-200 px-2.5 py-1.5 font-bold"
              />
            </label>
            <label className="col-span-2 space-y-1">
              <span className="font-semibold text-slate-600">Estimated Monthly Expenses</span>
              <input
                type="number"
                value={monthlyExpenses}
                onChange={(e) => setMonthlyExpenses(Math.max(0, Number(e.target.value) || 0))}
                className="w-full rounded-lg border border-sky-200 px-2.5 py-1.5 font-bold"
              />
            </label>
          </div>

          <div className="grid grid-cols-2 gap-2.5 rounded-xl border border-sky-100 bg-sky-50/50 p-3.5 text-xs">
            <div>
              <div className="text-slate-500">Monthly Installment</div>
              <div className="text-sm font-extrabold text-blue-700">
                {formatCurrencyAmount(Math.round(affordability.emi), prefs.currencyFormat)}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Total Repayment</div>
              <div className="text-sm font-bold text-slate-900">
                {formatCurrencyAmount(
                  Math.round(affordability.totalRepayment),
                  prefs.currencyFormat
                )}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Debt-to-Income (DTI)</div>
              <div className="text-sm font-extrabold text-slate-900">
                {affordability.dti.toFixed(1)}%
              </div>
            </div>
            <div>
              <div className="text-slate-500">Disposable Income</div>
              <div
                className={`text-sm font-extrabold ${
                  affordability.disposable >= 0 ? "text-emerald-700" : "text-rose-700"
                }`}
              >
                {formatCurrencyAmount(
                  Math.round(affordability.disposable),
                  prefs.currencyFormat
                )}
              </div>
            </div>
          </div>
          {(affordability.dti >= 40 || affordability.disposable < 0) && (
            <div className="flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50 p-2.5 text-[11px] text-amber-900">
              <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
              <span>Policy Warning: DTI ≥ 40% or negative disposable income after repayment.</span>
            </div>
          )}
        </section>
      </div>

      {/* 3. Applicant Comparison & Report Version History */}
      <div className="grid gap-6 lg:grid-cols-12 print:hidden">
        <section className="rounded-2xl border border-sky-200 bg-white p-6 shadow-sm lg:col-span-7 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-sm font-bold text-slate-900">
              <GitCompare className="h-4 w-4 text-blue-700" />
              Applicant Comparison
            </span>
            <select
              value={compareRef}
              onChange={(e) => setCompareRef(e.target.value)}
              className="rounded-xl border border-sky-200 bg-sky-50/50 px-3 py-1.5 text-xs font-semibold"
            >
              <option value="">Select case to compare...</option>
              {casesList
                .filter((c) => c.applicant_reference !== loanCase.applicantReference)
                .map((c) => (
                  <option key={c.case_id} value={c.applicant_reference}>
                    {c.applicant_reference} ({c.status})
                  </option>
                ))}
            </select>
          </div>
          {compareCase ? (
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-xl border border-sky-200 bg-sky-50/40 p-3 space-y-1">
                <div className="font-bold text-blue-800">{loanCase.applicantReference} (Active)</div>
                <div>C1 Risk: {cr?.riskCategory || "Pending"}</div>
                <div>C2 Profile: {fi?.profileName || "Pending"}</div>
                <div>C3 Well-being: {fc?.predictedClass || "Pending"}</div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 space-y-1">
                <div className="font-bold text-slate-800">{compareCase.applicant_reference}</div>
                <div>C1 Risk: {compareCase.assessments?.CR_01?.summary_label || "Pending"}</div>
                <div>C2 Profile: {compareCase.assessments?.FI_02?.summary_label || "Pending"}</div>
                <div>C3 Well-being: {compareCase.assessments?.FC_04?.summary_label || "Pending"}</div>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500">
              Select another saved loan case above to compare C1, C2, and C3 outcomes side-by-side.
            </p>
          )}
        </section>

        <section className="rounded-2xl border border-sky-200 bg-white p-6 shadow-sm lg:col-span-5 space-y-3">
          <div className="flex items-center gap-1.5 text-sm font-bold text-slate-900">
            <History className="h-4 w-4 text-blue-700" />
            Report Version History
          </div>
          {versions.length === 0 ? (
            <p className="text-xs text-slate-500">
              No saved versions yet. Click &quot;Save Version&quot; above to archive a snapshot.
            </p>
          ) : (
            <div className="space-y-2 max-h-36 overflow-y-auto text-xs">
              {versions.map((v) => (
                <div
                  key={v.version}
                  className="flex items-center justify-between rounded-lg border border-sky-100 bg-sky-50/40 px-3 py-2"
                >
                  <div>
                    <span className="font-bold text-blue-800">{v.version}</span> · {v.decision} (
                    {v.completedCount}/3)
                  </div>
                  <span className="text-[11px] text-slate-500">
                    {formatOfficerDate(v.savedAt, prefs.dateFormat)}
                  </span>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* 4. Bank Officer Review & Human-Led Decision */}
      <form
        onSubmit={handleSaveDecision}
        className="rounded-2xl border border-sky-200 bg-white p-6 shadow-sm space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-base font-bold text-slate-900">
            <ClipboardCheck className="h-4 w-4 text-blue-700" />
            Bank Officer Review &amp; Final Human-Led Decision
          </div>
          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 border border-emerald-200 px-3 py-0.5 text-[11px] font-bold text-emerald-800">
            <CheckCircle2 className="h-3.5 w-3.5" />
            Human-in-the-Loop Policy
          </span>
        </div>

        <div className="grid gap-3 sm:grid-cols-2 text-xs">
          <label className="space-y-1">
            <span className="font-semibold text-slate-700">Officer Observations</span>
            <textarea
              rows={2}
              value={officerObs}
              onChange={(e) => setOfficerObs(e.target.value)}
              placeholder="Enter underwriting observations..."
              className="w-full rounded-xl border border-sky-200 bg-sky-50/30 p-3 text-slate-900"
            />
          </label>
          <label className="space-y-1">
            <span className="font-semibold text-slate-700">
              Document Verification / Requested Info Reason
            </span>
            <textarea
              rows={2}
              value={docFindings}
              onChange={(e) => setDocFindings(e.target.value)}
              placeholder="Document verification findings or reason for requesting additional info..."
              className="w-full rounded-xl border border-sky-200 bg-sky-50/30 p-3 text-slate-900"
            />
          </label>
        </div>

        <div className="grid gap-3 sm:grid-cols-12 items-end text-xs">
          <label className="sm:col-span-4 space-y-1">
            <span className="font-semibold text-slate-700">Final Officer Decision</span>
            <select
              value={decisionChoice}
              onChange={(e) => setDecisionChoice(e.target.value)}
              className="w-full rounded-xl border border-sky-200 bg-white px-3 py-2.5 text-sm font-semibold text-slate-900"
            >
              <option value="Pending">Pending Review</option>
              <option value="Approve">Approve</option>
              <option value="Approve with Adjusted Terms">Approve with Adjusted Terms</option>
              <option value="Request Additional Information">Request Additional Information</option>
              <option value="Send for Further Review">Send for Further Review</option>
              <option value="Decline">Reject / Decline</option>
            </select>
          </label>
          <label className="sm:col-span-6 space-y-1">
            <span className="font-semibold text-slate-700">Decision Reason</span>
            <input
              type="text"
              value={decisionReason}
              onChange={(e) => setDecisionReason(e.target.value)}
              placeholder="Justification for final lending decision..."
              className="w-full rounded-xl border border-sky-200 bg-white px-3.5 py-2.5 text-sm text-slate-900"
            />
          </label>
          <div className="sm:col-span-2 print:hidden">
            <button
              type="submit"
              className="w-full rounded-xl bg-blue-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-blue-800"
            >
              Save Decision
            </button>
          </div>
        </div>

        <p className="text-[11px] text-slate-500">
          AI assessments support the officer&apos;s review and never automatically approve or reject any loan application.
        </p>
      </form>
    </div>
  );
}

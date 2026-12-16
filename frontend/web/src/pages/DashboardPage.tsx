import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  BarChart3,
  Briefcase,
  CheckCircle2,
  ClipboardCheck,
  Database,
  FileCheck2,
  Globe,
  History,
  Landmark,
  RefreshCw,
  RotateCcw,
  Scale,
  Search,
  ShieldCheck,
  Sliders,
  Smartphone,
} from "lucide-react";
import { formatGreetingName, useAuth } from "../context/AuthContext";
import { OfficerDecisionRecord, useLoanCase } from "../context/LoanCaseContext";
import { apiPost } from "../api/client";
import MetricCard from "../components/MetricCard";
import PasswordInput from "../components/PasswordInput";
import Reveal from "../components/Reveal";

const LOAN_APPROVAL_PURPOSES = [
  {
    badge: "Purpose 01 · Creditworthiness",
    title: "Thin-File Default Risk & Affordability Screening",
    description:
      "Evaluate loan repayment risk for applicants with limited or no traditional credit bureau history using calibrated payment-difficulty probability (PD), debt-service ratios, and institutional policy cutoffs.",
    outcomes: [
      "Calibrated PD estimate vs bank risk cutoff",
      "Loan-to-income & monthly installment strain checks",
      "First-line YES / NO screening recommendation",
    ],
    to: "/applicant-assessment",
    cta: "Screen Loan Applicant",
    icon: ClipboardCheck,
  },
  {
    badge: "Purpose 02 · Borderline Recourse",
    title: "Actionable Counterfactuals & Loan Restructuring",
    description:
      "When an application does not qualify under initial terms, identify exact parameter changes (lower requested credit, extended tenure / smaller installment, or co-applicant income) to help the borrower qualify.",
    outcomes: [
      "Automated counterfactual target generation",
      "One-click target application to screening form",
      "Interactive What-If loan restructuring simulator",
    ],
    to: "/applicant-assessment",
    cta: "Open Recourse Simulator",
    icon: Sliders,
  },
  {
    badge: "Purpose 03 · Inclusion Context",
    title: "Digital Financial Inclusion & Access Profiling",
    description:
      "Assess an applicant's connectivity, account ownership, digital payment adoption, digital safety, and emergency financial resilience to ensure underserved borrowers are evaluated fairly.",
    outcomes: [
      "5 normalized inclusion dimensions (0–100)",
      "K-Means cluster profile & community gap context",
      "Actionable follow-up recommendations & PDF report",
    ],
    to: "/financial-inclusion",
    cta: "Assess Financial Inclusion",
    icon: Smartphone,
  },
  {
    badge: "Purpose 04 · Behavioral Resilience",
    title: "Financial Well-being & Officer Interview Guidance",
    description:
      "Measure saving habits, budgeting discipline, financial knowledge, and goal planning to surface capability strengths, gaps, and structured interview questions before final sign-off.",
    outcomes: [
      "Low / Medium / High well-being classification",
      "Local SHAP drivers & capability gap flags",
      "Guided bank officer interview questions & export",
    ],
    to: "/financial-wellbeing",
    cta: "Evaluate Well-being",
    icon: Briefcase,
  },
  {
    badge: "Purpose 05 · Governance & Fairness",
    title: "Fairness Auditing, Calibration & Market Context",
    description:
      "Support responsible lending governance by inspecting subgroup fairness metrics, probability calibration curves across benchmark datasets, and external market risk context.",
    outcomes: [
      "Subgroup fairness & bootstrap confidence intervals",
      "Reliability calibration curves & feature ablation",
      "Macroeconomic market risk integration slot",
    ],
    to: "/credit-risk",
    cta: "Inspect Fairness Benchmarks",
    secondaryTo: "/market-risk",
    secondaryCta: "Market Risk Status",
    icon: Scale,
  },
];

const APPROVAL_CHECKLIST = [
  "Verify applicant identity, income proof, and collateral cues",
  "Review calibrated PD against the bank policy risk cutoff",
  "Check affordability ratio and monthly installment share",
  "Inspect SHAP attributions, inclusion profile, and well-being gaps",
  "Document final credit decision and export CSV/PDF audit summary",
];

export default function DashboardPage() {
  const { user, isAdmin } = useAuth();
  const {
    loanCase,
    dbStatus,
    casesList,
    refreshDatabaseState,
    setApplicantReference,
    selectCase,
    saveOfficerDecision,
    cancelLoanCase,
    resetLoanCase,
  } = useLoanCase();
  const [refInput, setRefInput] = useState(loanCase.applicantReference);
  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("All");
  const [decisionStatus, setDecisionStatus] = useState<OfficerDecisionRecord["status"]>(
    loanCase.officerDecision?.status || "Pending"
  );
  const [decisionNotes, setDecisionNotes] = useState(loanCase.officerDecision?.notes || "");
  const [savedNotice, setSavedNotice] = useState(false);

  // PostgreSQL quick-connect form state
  const [pgHost, setPgHost] = useState("127.0.0.1");
  const [pgPort, setPgPort] = useState("5433");
  const [pgDb, setPgDb] = useState("finsight_banking");
  const [pgUser, setPgUser] = useState("postgres");
  const [pgPassword, setPgPassword] = useState("");
  const [pgError, setPgError] = useState<string | null>(null);
  const [pgConnecting, setPgConnecting] = useState(false);

  async function handleConnectPostgres(e: React.FormEvent) {
    e.preventDefault();
    setPgError(null);
    setPgConnecting(true);
    try {
      await apiPost("/api/banking/configure", {
        host: pgHost,
        port: Number(pgPort),
        database: pgDb,
        username: pgUser,
        password: pgPassword,
      });
      setPgPassword("");
      await refreshDatabaseState();
    } catch (err: any) {
      setPgError(err.message || "Could not connect to PostgreSQL.");
    } finally {
      setPgConnecting(false);
    }
  }

  useEffect(() => {
    setRefInput(loanCase.applicantReference);
    setDecisionStatus(loanCase.officerDecision?.status || "Pending");
    setDecisionNotes(loanCase.officerDecision?.notes || "");
  }, [loanCase.applicantReference, loanCase.officerDecision]);

  const completedCount = [
    loanCase.creditRisk,
    loanCase.financialInclusion,
    loanCase.financialWellbeing,
  ].filter(Boolean).length;

  const pendingCasesCount = casesList.filter(
    (c) => c.status === "Pending" || c.status === "In Review"
  ).length;
  const approvedCasesCount = casesList.filter((c) => c.status === "Approved").length;
  const adjustedCasesCount = casesList.filter((c) => c.status === "Restructured").length;
  const declinedCasesCount = casesList.filter((c) => c.status === "Declined").length;

  const completedLabels = [
    loanCase.creditRisk ? "Credit Risk" : null,
    loanCase.financialInclusion ? "Inclusion" : null,
    loanCase.financialWellbeing ? "Well-being" : null,
  ].filter((x): x is string => Boolean(x));

  const riskCategory = loanCase.creditRisk?.riskCategory || "";
  const riskTone: "blue" | "emerald" | "amber" | "rose" = !loanCase.creditRisk
    ? "blue"
    : /high/i.test(riskCategory)
    ? "rose"
    : /moderate|medium/i.test(riskCategory)
    ? "amber"
    : "emerald";

  function jumpToPendingQueue() {
    setStatusFilter("Pending");
    document.getElementById("loan-queue")?.scrollIntoView({ behavior: "smooth" });
  }

  const hour = new Date().getHours();
  const timeGreeting =
    hour < 12 ? "Good Morning" : hour < 17 ? "Good Afternoon" : "Good Evening";
  const officerName =
    formatGreetingName(user?.fullName) ||
    (user?.officerId ? `Officer ${user.officerId}` : "Bank Officer");

  const filteredCases = casesList.filter((c) => {
    const matchesStatus = statusFilter === "All" || c.status === statusFilter;
    const q = searchQuery.trim().toLowerCase();
    const matchesQuery =
      !q ||
      c.applicant_reference.toLowerCase().includes(q) ||
      (c.applicant_name || "").toLowerCase().includes(q);
    return matchesStatus && matchesQuery;
  });

  async function handleSaveDecision(e: React.FormEvent) {
    e.preventDefault();
    await saveOfficerDecision(decisionStatus, decisionNotes);
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 3000);
  }

  return (
    <div className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6 lg:px-8">
      {/* Greeting Banner */}
      <div className="dashboard-banner relative overflow-hidden rounded-3xl border border-sky-200/80 bg-gradient-to-r from-white via-sky-50 to-blue-100/75 px-6 py-7 shadow-sm sm:px-8">
        <div className="relative flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-3xl space-y-1.5">
            <p className="text-sm font-medium text-slate-500">
              Take control of your loan portfolio with real-time decision insights
            </p>
            <h1 className="text-3xl font-semibold tracking-tight text-slate-900 sm:text-4xl">
              {timeGreeting}, {officerName} <span aria-hidden="true">👋</span>
            </h1>
          </div>
          <div className="flex flex-wrap gap-3 shrink-0">
            <Link
              to="/applicant-assessment?flow=assessment"
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-5 py-3 text-sm font-bold text-white shadow-md shadow-blue-600/20 transition hover:from-blue-800 hover:to-sky-600"
            >
              Start Loan Assessment
              <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>
      </div>

      {/* Officer KPI Strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label={casesList.length > 0 ? "Pending Reviews" : "Current Application"}
          value={casesList.length > 0 ? `${pendingCasesCount} Pending` : loanCase.applicantReference}
          subtext={
            casesList.length > 0
              ? `Out of ${casesList.length} total applications`
              : `Decision status: ${decisionStatus}`
          }
          tone={pendingCasesCount > 0 ? "amber" : "blue"}
          icon={<ClipboardCheck className="h-4 w-4" />}
          onClick={dbStatus?.connected ? jumpToPendingQueue : undefined}
        />
        <MetricCard
          label="Decisions Recorded"
          value={
            casesList.length > 0
              ? `${approvedCasesCount} Approved`
              : dbStatus?.connected
              ? "0 Decided"
              : "Active Case"
          }
          subtext={
            casesList.length > 0
              ? `${adjustedCasesCount} Adjusted · ${declinedCasesCount} Declined`
              : "Submit a case decision to track outcomes"
          }
          tone="emerald"
          icon={<CheckCircle2 className="h-4 w-4" />}
        />
        <MetricCard
          label="Active Case Progress"
          value={`${completedCount} / 3 Checks`}
          subtext={
            completedCount === 0
              ? `No checks run yet for ${loanCase.applicantReference}`
              : completedCount === 3
              ? "All 3 checks complete — Ready to decide"
              : `${completedLabels.join(", ")} completed · ${3 - completedCount} left`
          }
          tone={completedCount === 3 ? "emerald" : "sky"}
          icon={<FileCheck2 className="h-4 w-4" />}
        />
        <MetricCard
          label="Active Case Risk"
          value={loanCase.creditRisk ? loanCase.creditRisk.riskCategory : "Not Screened"}
          subtext={
            loanCase.creditRisk
              ? `Default risk ${(loanCase.creditRisk.probability * 100).toFixed(1)}% · ${
                  loanCase.creditRisk.recommendation
                }`
              : "Run Credit Screening to view default risk"
          }
          tone={riskTone}
          icon={<ShieldCheck className="h-4 w-4" />}
        />
      </div>

      {/* POSTGRESQL QUICK-CONNECT PANEL IF OFFLINE (ADMIN ONLY) */}
      {isAdmin && dbStatus && !dbStatus.connected && (
        <form
          onSubmit={handleConnectPostgres}
          className="rounded-2xl border border-amber-200 bg-amber-50 p-5 text-xs text-amber-900 space-y-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <strong>Connect Local PostgreSQL (`finsight_banking`):</strong> Enter your PostgreSQL
              17 password below to save credentials to{" "}
              <code className="rounded bg-amber-100 px-1.5 py-0.5 font-mono">frontend/api/.env</code>{" "}
              and auto-create all 5 banking tables.
            </div>
            <button
              type="button"
              onClick={() => refreshDatabaseState()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-amber-300 bg-white px-3 py-1.5 font-bold text-amber-900 hover:bg-amber-100"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry Connection
            </button>
          </div>

          {pgError && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-rose-800">
              {pgError}
            </div>
          )}

          <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-6">
            <input
              type="text"
              required
              value={pgHost}
              onChange={(e) => setPgHost(e.target.value)}
              placeholder="Host"
              className="rounded-xl border border-amber-200 bg-white px-3 py-2 text-xs text-slate-900"
            />
            <input
              type="number"
              required
              value={pgPort}
              onChange={(e) => setPgPort(e.target.value)}
              placeholder="Port"
              className="rounded-xl border border-amber-200 bg-white px-3 py-2 text-xs text-slate-900"
            />
            <input
              type="text"
              required
              value={pgDb}
              onChange={(e) => setPgDb(e.target.value)}
              placeholder="Database"
              className="rounded-xl border border-amber-200 bg-white px-3 py-2 text-xs text-slate-900"
            />
            <input
              type="text"
              required
              value={pgUser}
              onChange={(e) => setPgUser(e.target.value)}
              placeholder="Username"
              className="rounded-xl border border-amber-200 bg-white px-3 py-2 text-xs text-slate-900"
            />
            <PasswordInput
              required
              value={pgPassword}
              onChange={(e) => setPgPassword(e.target.value)}
              placeholder="PostgreSQL password"
              inputClassName="rounded-xl border border-amber-200 bg-white px-3 py-2 text-xs text-slate-900"
            />
            <button
              type="submit"
              disabled={pgConnecting}
              className="rounded-xl bg-blue-700 px-4 py-2 font-bold text-white hover:bg-blue-800 disabled:opacity-60"
            >
              {pgConnecting ? "Connecting..." : "Connect PostgreSQL"}
            </button>
          </div>
        </form>
      )}

      {/* UNIFIED LOAN APPROVAL CASE DOSSIER */}
      <Reveal>
        <section className="rounded-3xl border border-sky-200 bg-white p-6 shadow-sm space-y-6 sm:p-7">
          <div className="flex flex-col gap-4 border-b border-sky-100 pb-5 lg:flex-row lg:items-center lg:justify-between">
            <div>
              <div className="inline-flex items-center gap-2 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
                Connected Loan Case File · {completedCount}/3 AI Checks Completed
              </div>
              <h2 className="mt-2 text-xl font-extrabold text-slate-900">
                Unified Loan Approval Dossier ({loanCase.applicantReference})
              </h2>
              <p className="mt-1 text-xs text-slate-500">
                Run each component for the active applicant below—results automatically sync here
                for your final underwriting decision.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={refInput}
                onChange={(e) => setRefInput(e.target.value)}
                placeholder="Applicant Ref (e.g. APP-2026-0418)"
                className="rounded-xl border border-sky-200 bg-sky-50/50 px-3 py-2 text-xs font-semibold text-slate-800 focus:border-blue-500 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setApplicantReference(refInput)}
                className="rounded-xl border border-sky-200 bg-sky-50 px-3.5 py-2 text-xs font-bold text-blue-700 hover:bg-sky-100"
              >
                Set Active Case
              </button>
              <button
                type="button"
                onClick={() => {
                  resetLoanCase();
                  setRefInput("APP-2026-0418");
                  setDecisionStatus("Pending");
                  setDecisionNotes("");
                }}
                className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-600 hover:bg-slate-50"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset
              </button>
            </div>
          </div>

          {/* 4-Component Live Status Grid */}
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            {/* 01 Credit Risk */}
            <div className="bg-card-ice flex flex-col justify-between rounded-2xl border border-sky-100 p-4">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-bold uppercase tracking-wider text-blue-700">
                    Step 1 · Credit Risk (Primary)
                  </span>
                  {loanCase.creditRisk ? (
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                        loanCase.creditRisk.recommendation === "YES"
                          ? "bg-emerald-100 text-emerald-800"
                          : "bg-rose-100 text-rose-800"
                      }`}
                    >
                      {loanCase.creditRisk.recommendation}
                    </span>
                  ) : (
                    <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-500">
                      Pending
                    </span>
                  )}
                </div>
                {loanCase.creditRisk ? (
                  <div className="mt-3 space-y-1 text-xs text-slate-700">
                    <div className="text-lg font-extrabold text-slate-900">
                      PD {(loanCase.creditRisk.probability * 100).toFixed(1)}%
                    </div>
                    <div>
                      Tier: <strong>{loanCase.creditRisk.riskCategory}</strong> (Cutoff{" "}
                      {(loanCase.creditRisk.threshold * 100).toFixed(1)}%)
                    </div>
                    <div className="text-[11px] text-slate-500">
                      Loan: {loanCase.creditRisk.requestedCredit.toLocaleString()} · Updated{" "}
                      {loanCase.creditRisk.updatedAt}
                    </div>
                  </div>
                ) : (
                  <p className="mt-3 text-xs text-slate-500">
                    Run thin-file credit screening to evaluate PD and counterfactual recourse.
                  </p>
                )}
              </div>
              <Link
                to="/applicant-assessment?flow=assessment"
                className="mt-4 inline-flex items-center gap-1 text-xs font-bold text-blue-700 hover:underline"
              >
                {loanCase.creditRisk ? "Review / Re-run Step 1" : "Start Step 1 Screening"}
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>

            {/* 02 Financial Inclusion */}
            <div className="bg-card-ice flex flex-col justify-between rounded-2xl border border-sky-100 p-4">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-bold uppercase tracking-wider text-blue-700">
                    Step 2 · Inclusion (Support)
                  </span>
                  {loanCase.financialInclusion ? (
                    <span className="rounded-full bg-sky-100 px-2 py-0.5 text-[10px] font-bold text-blue-800">
                      Cluster {loanCase.financialInclusion.clusterId}
                    </span>
                  ) : (
                    <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-500">
                      Pending
                    </span>
                  )}
                </div>
                {loanCase.financialInclusion ? (
                  <div className="mt-3 space-y-1 text-xs text-slate-700">
                    <div className="text-base font-extrabold text-slate-900">
                      {loanCase.financialInclusion.profileName}
                    </div>
                    <div>
                      Follow-up actions:{" "}
                      <strong>{loanCase.financialInclusion.suggestedActionsCount}</strong>
                    </div>
                    <div className="text-[11px] text-slate-500">
                      Updated {loanCase.financialInclusion.updatedAt}
                    </div>
                  </div>
                ) : (
                  <p className="mt-3 text-xs text-slate-500">
                    Assess 5-dimension digital access, usage, safety, and resilience context.
                  </p>
                )}
              </div>
              <Link
                to="/financial-inclusion?flow=assessment"
                className="mt-4 inline-flex items-center gap-1 text-xs font-bold text-blue-700 hover:underline"
              >
                {loanCase.financialInclusion ? "Review Step 2 Profile" : "Run Step 2 Inclusion Form"}
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>

            {/* 03 Market Risk */}
            <div className="bg-card-ice flex flex-col justify-between rounded-2xl border border-sky-100 p-4">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-bold uppercase tracking-wider text-blue-700">
                    03 · Market Risk
                  </span>
                  <span className="rounded-full bg-blue-50 px-2 py-0.5 text-[10px] font-semibold text-blue-700">
                    Context Slot
                  </span>
                </div>
                <div className="mt-3 space-y-1 text-xs text-slate-600">
                  <div className="text-sm font-bold text-slate-900">Macro Context Reserved</div>
                  <p>
                    External macro conditions slot preserved without altering backend models.
                  </p>
                </div>
              </div>
              <Link
                to="/market-risk"
                className="mt-4 inline-flex items-center gap-1 text-xs font-bold text-blue-700 hover:underline"
              >
                View Market Status
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>

            {/* 04 Financial Well-being */}
            <div className="bg-card-ice flex flex-col justify-between rounded-2xl border border-sky-100 p-4">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-bold uppercase tracking-wider text-blue-700">
                    Step 3 · Well-being (Support)
                  </span>
                  {loanCase.financialWellbeing ? (
                    <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-bold text-emerald-800">
                      {loanCase.financialWellbeing.predictedClass}
                    </span>
                  ) : (
                    <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-500">
                      Pending
                    </span>
                  )}
                </div>
                {loanCase.financialWellbeing ? (
                  <div className="mt-3 space-y-1 text-xs text-slate-700">
                    <div className="text-lg font-extrabold text-slate-900">
                      {loanCase.financialWellbeing.predictedClass} Band
                    </div>
                    <div>
                      Confidence:{" "}
                      <strong>{(loanCase.financialWellbeing.confidence * 100).toFixed(1)}%</strong>{" "}
                      · Gaps: <strong>{loanCase.financialWellbeing.gapCount}</strong>
                    </div>
                    <div className="text-[11px] text-slate-500">
                      Updated {loanCase.financialWellbeing.updatedAt}
                    </div>
                  </div>
                ) : (
                  <p className="mt-3 text-xs text-slate-500">
                    Evaluate saving, budgeting, capability gaps, and officer interview questions.
                  </p>
                )}
              </div>
              <Link
                to="/financial-wellbeing?flow=assessment"
                className="mt-4 inline-flex items-center gap-1 text-xs font-bold text-blue-700 hover:underline"
              >
                {loanCase.financialWellbeing ? "Review Step 3 Well-being" : "Run Step 3 Check"}
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          </div>

          {/* Bank Officer Final Decision Record */}
          <form
            id="decision"
            onSubmit={handleSaveDecision}
            className="rounded-2xl border border-sky-200/80 bg-sky-50/60 p-4 sm:p-5 space-y-3"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-sm font-bold text-slate-900">
                Bank Officer Final Lending Decision ({loanCase.applicantReference})
              </span>
              {loanCase.officerDecision && (
                <span className="text-xs font-semibold text-blue-700">
                  Recorded: {loanCase.officerDecision.status} ({loanCase.officerDecision.updatedAt})
                </span>
              )}
            </div>
            <div className="grid gap-3 md:grid-cols-12">
              <div className="md:col-span-4">
                <select
                  value={decisionStatus}
                  onChange={(e) =>
                    setDecisionStatus(e.target.value as OfficerDecisionRecord["status"])
                  }
                  className="w-full rounded-xl border border-sky-200 bg-white px-3 py-2.5 text-sm font-semibold text-slate-800"
                >
                  <option value="Pending">Pending Review</option>
                  <option value="Approve">Approve Loan</option>
                  <option value="Approve with Adjusted Terms">
                    Approve with Adjusted Terms (Recourse)
                  </option>
                  <option value="Decline">Decline Loan</option>
                </select>
              </div>
              <div className="md:col-span-6">
                <input
                  type="text"
                  value={decisionNotes}
                  onChange={(e) => setDecisionNotes(e.target.value)}
                  placeholder="Underwriting notes (income verification, collateral, interview remarks)..."
                  className="w-full rounded-xl border border-sky-200 bg-white px-3.5 py-2.5 text-sm text-slate-800"
                />
              </div>
              <div className="md:col-span-2">
                <button
                  type="submit"
                  className="w-full rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-4 py-2.5 text-sm font-bold text-white shadow-sm hover:from-blue-800 hover:to-sky-600"
                >
                  Save Decision
                </button>
              </div>
            </div>
            {savedNotice && (
              <p className="text-xs font-semibold text-emerald-700">
                Officer decision saved to active loan case {loanCase.applicantReference}.
              </p>
            )}
          </form>

          {/* Decision History & Audit Trail */}
          {(loanCase.decisionHistory.length > 0 || loanCase.auditLogs.length > 0) && (
            <div className="grid gap-4 pt-2 lg:grid-cols-2">
              <div className="rounded-2xl border border-sky-100 bg-sky-50/40 p-4 space-y-2.5">
                <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-blue-800">
                  <History className="h-3.5 w-3.5" />
                  Underwriting Decision History
                </div>
                <div className="space-y-2 max-h-48 overflow-y-auto">
                  {loanCase.decisionHistory.map((d) => (
                    <div
                      key={d.decision_id}
                      className="rounded-xl border border-sky-100 bg-white px-3 py-2 text-xs"
                    >
                      <div className="flex items-center justify-between font-bold text-slate-900">
                        <span>{d.decision}</span>
                        <span className="text-[10px] font-normal text-slate-400">
                          {new Date(d.decided_at).toLocaleString()}
                        </span>
                      </div>
                      <p className="mt-0.5 text-slate-600">{d.notes || "No remarks added."}</p>
                      <div className="mt-0.5 text-[10px] text-blue-700">
                        Officer: {d.officer_id || "System"}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="rounded-2xl border border-sky-100 bg-sky-50/40 p-4 space-y-2.5">
                <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-blue-800">
                  <Database className="h-3.5 w-3.5" />
                  PostgreSQL Case Audit Log
                </div>
                <div className="space-y-2 max-h-48 overflow-y-auto">
                  {loanCase.auditLogs.map((log) => (
                    <div
                      key={log.log_id}
                      className="rounded-xl border border-sky-100 bg-white px-3 py-2 text-xs"
                    >
                      <div className="flex items-center justify-between font-semibold text-slate-800">
                        <span>{log.action}</span>
                        <span className="text-[10px] text-slate-400">
                          {new Date(log.created_at).toLocaleString()}
                        </span>
                      </div>
                      <p className="mt-0.5 text-[11px] text-slate-600">{log.details}</p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </section>
      </Reveal>

      {/* POSTGRESQL LOAN APPLICATIONS QUEUE */}
      {dbStatus?.connected && (
        <Reveal>
          <section
            id="loan-queue"
            className="rounded-3xl border border-sky-200 bg-white p-6 shadow-sm space-y-4 sm:p-7"
          >
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="text-lg font-extrabold text-slate-900">
                  Bank Loan Applications Queue (PostgreSQL)
                </h2>
                <p className="text-xs text-slate-500">
                  Select any loan case to load its saved AI assessments and audit history.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Search case ref..."
                    className="rounded-xl border border-sky-200 bg-sky-50/40 pl-8 pr-3 py-1.5 text-xs focus:border-blue-500 focus:outline-none"
                  />
                </div>
                <select
                  value={statusFilter}
                  onChange={(e) => setStatusFilter(e.target.value)}
                  className="rounded-xl border border-sky-200 bg-sky-50/40 px-3 py-1.5 text-xs font-semibold text-slate-700"
                >
                  {["All", "Pending", "In Review", "Approved", "Restructured", "Declined"].map(
                    (s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    )
                  )}
                </select>
                <button
                  type="button"
                  onClick={() => refreshDatabaseState()}
                  className="rounded-xl border border-sky-200 bg-white p-2 text-blue-700 hover:bg-sky-50"
                  title="Refresh queue"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div className="overflow-x-auto rounded-2xl border border-sky-100">
              <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                <thead className="bg-sky-50/80 text-slate-700">
                  <tr>
                    <th className="px-4 py-3 font-bold">Case Ref</th>
                    <th className="px-4 py-3 font-bold">Status</th>
                    <th className="px-4 py-3 font-bold">Requested Loan</th>
                    <th className="px-4 py-3 font-bold">01 Credit Risk</th>
                    <th className="px-4 py-3 font-bold">02 Inclusion</th>
                    <th className="px-4 py-3 font-bold">04 Well-being</th>
                    <th className="px-4 py-3 font-bold">Updated</th>
                    <th className="px-4 py-3 font-bold text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {filteredCases.length === 0 ? (
                    <tr>
                      <td colSpan={8} className="px-4 py-6 text-center text-slate-400">
                        No loan cases match this filter.
                      </td>
                    </tr>
                  ) : (
                    filteredCases.map((c) => {
                      const active = c.applicant_reference === loanCase.applicantReference;
                      return (
                        <tr
                          key={c.case_id}
                          className={active ? "bg-sky-50/70" : "hover:bg-slate-50"}
                        >
                          <td className="px-4 py-3 font-bold text-slate-900">
                            {c.applicant_reference}
                          </td>
                          <td className="px-4 py-3">
                            <span className="rounded-full bg-sky-100 px-2.5 py-0.5 text-[11px] font-bold text-blue-800">
                              {c.status}
                            </span>
                          </td>
                          <td className="px-4 py-3 text-slate-700">
                            {c.requested_amount !== null
                              ? c.requested_amount.toLocaleString()
                              : "—"}
                          </td>
                          <td className="px-4 py-3 text-slate-700">
                            {c.assessments?.CR_01?.summary_label || "—"}
                          </td>
                          <td className="px-4 py-3 text-slate-700">
                            {c.assessments?.FI_02?.summary_label || "—"}
                          </td>
                          <td className="px-4 py-3 text-slate-700">
                            {c.assessments?.FC_04?.summary_label || "—"}
                          </td>
                          <td className="px-4 py-3 text-slate-500">
                            {new Date(c.updated_at).toLocaleDateString()}
                          </td>
                          <td className="px-4 py-3 text-right space-x-1.5 whitespace-nowrap">
                            <button
                              type="button"
                              onClick={() => selectCase(c.applicant_reference)}
                              className="rounded-lg bg-blue-600 px-3 py-1 text-[11px] font-bold text-white hover:bg-blue-700"
                            >
                              {active ? "Active" : "Open Case"}
                            </button>
                            {(c.status === "Pending" || c.status === "In Review") && (
                              <button
                                type="button"
                                onClick={async () => {
                                  if (
                                    window.confirm(
                                      `Cancel incomplete loan application ${c.applicant_reference}?`
                                    )
                                  ) {
                                    await cancelLoanCase(c.applicant_reference);
                                  }
                                }}
                                className="rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1 text-[11px] font-bold text-rose-700 hover:bg-rose-100"
                              >
                                Cancel
                              </button>
                            )}
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </Reveal>
      )}

      {/* Main Purposes of Loan Approval */}
      <section className="space-y-4">
        <div>
          <span className="text-xs font-bold uppercase tracking-widest text-blue-600">
            Why This Platform Supports Underwriting
          </span>
          <h2 className="mt-1 text-2xl font-extrabold tracking-tight text-slate-900">
            Main Purposes in the Loan Approval Process
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Each analytical component serves a distinct purpose in helping bank officers make
            fair, explainable, and well-documented credit decisions.
          </p>
        </div>

        <div className="grid gap-6 md:grid-cols-2">
          {LOAN_APPROVAL_PURPOSES.map((item, idx) => {
            const Icon = item.icon;
            return (
              <Reveal key={item.title} delay={idx * 90}>
              <div
                className="bg-card-ice flex h-full flex-col justify-between rounded-3xl border border-sky-200/80 p-6 shadow-sm transition hover:-translate-y-0.5 hover:shadow-md"
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-3 py-1.5 text-xs font-bold text-white shadow-sm">
                      <Icon className="h-4 w-4" />
                      {item.badge}
                    </span>
                  </div>
                  <h3 className="mt-4 text-lg font-bold text-slate-900">{item.title}</h3>
                  <p className="mt-2 text-sm leading-relaxed text-slate-600">{item.description}</p>
                  <ul className="mt-4 space-y-1.5">
                    {item.outcomes.map((out) => (
                      <li key={out} className="flex items-start gap-2 text-xs text-slate-700">
                        <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-sky-600" />
                        <span>{out}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="mt-5 flex flex-wrap gap-2 border-t border-sky-100 pt-4">
                  <Link
                    to={item.to}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:from-blue-800 hover:to-sky-600"
                  >
                    {item.cta}
                    <ArrowRight className="h-3.5 w-3.5" />
                  </Link>
                  {item.secondaryTo && (
                    <Link
                      to={item.secondaryTo}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-white px-3.5 py-2 text-xs font-semibold text-blue-700 hover:bg-sky-50"
                    >
                      <Globe className="h-3.5 w-3.5" />
                      {item.secondaryCta}
                    </Link>
                  )}
                </div>
              </div>
              </Reveal>
            );
          })}
        </div>
      </section>

      {/* Officer Loan Approval Checklist */}
      <Reveal direction="scale">
      <section className="dashboard-banner rounded-3xl border border-sky-200/80 bg-gradient-to-br from-white via-sky-50/90 to-blue-100/60 p-6 shadow-sm sm:p-8">
        <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-2xl space-y-3">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-200 bg-sky-100 px-3 py-1 text-xs font-bold uppercase tracking-wider text-blue-800">
              Bank Officer Underwriting Checklist
            </span>
            <h3 className="text-xl font-extrabold text-slate-900">
              Recommended Steps Before Final Loan Sign-Off
            </h3>
            <div className="space-y-2 pt-1">
              {APPROVAL_CHECKLIST.map((step, i) => (
                <div key={step} className="flex items-start gap-2.5 text-sm text-slate-700">
                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-blue-600 to-sky-500 text-[11px] font-extrabold text-white mt-0.5">
                    {i + 1}
                  </span>
                  <span>{step}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="flex flex-col gap-3 shrink-0">
            <Link
              to="/applicant-assessment"
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-5 py-3 text-sm font-bold text-white shadow-md transition hover:from-blue-800 hover:to-sky-600"
            >
              Launch Applicant Assessment
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              to="/financial-wellbeing"
              className="inline-flex items-center justify-center gap-2 rounded-xl border border-sky-200 bg-white px-5 py-3 text-sm font-semibold text-blue-700 hover:bg-sky-50"
            >
              Open Financial Well-being
            </Link>
          </div>
        </div>
      </section>
      </Reveal>
    </div>
  );
}

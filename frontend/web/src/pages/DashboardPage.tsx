import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  Database,
  History,
  Landmark,
  Loader2,
  RefreshCw,
  RotateCcw,
  Search,
} from "lucide-react";
import { formatGreetingName, useAuth } from "../context/AuthContext";
import { OfficerDecisionRecord, useLoanCase } from "../context/LoanCaseContext";
import { apiPost } from "../api/client";
import ApplicantProfilesSection from "../components/ApplicantProfilesSection";
import LoanOperationsOverview from "../components/LoanOperationsOverview";
import MetricCard from "../components/MetricCard";
import PasswordInput from "../components/PasswordInput";
import SettingsSection from "../components/SettingsSection";

function getTimeGreeting(date: Date): { greeting: string; subtitle: string } {
  const hour = date.getHours();
  if (hour >= 5 && hour < 12) {
    return {
      greeting: "Good Morning",
      subtitle: "Start your day with real-time loan screening and portfolio insights.",
    };
  }
  if (hour >= 12 && hour < 17) {
    return {
      greeting: "Good Afternoon",
      subtitle: "Here is your afternoon loan assessment and underwriting overview.",
    };
  }
  if (hour >= 17 && hour < 21) {
    return {
      greeting: "Good Evening",
      subtitle: "Review pending applications and finalize today's lending decisions.",
    };
  }
  return {
    greeting: "Good Night",
    subtitle: "Reviewing late-shift loan applications and pending underwriting cases.",
  };
}

const APPROVAL_CHECKLIST = [
  "Verify applicant identity, income documentation, and collateral records",
  "Review applicant default risk assessment against bank lending policy",
  "Check debt-service ratio and monthly installment affordability",
  "Review financial inclusion profile, saving habits, and resilience indicators",
  "Record final lending decision and archive audit remarks",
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
  const [queueRefreshing, setQueueRefreshing] = useState(false);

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

  const totalApplicationsCount = casesList.length > 0 ? casesList.length : 1;
  const pendingCasesCount = casesList.filter((c) => c.status === "Pending").length;
  const underReviewCount = casesList.filter((c) => c.status === "In Review").length;
  const approvedCasesCount = casesList.filter((c) => c.status === "Approved").length;
  const adjustedCasesCount = casesList.filter((c) => c.status === "Restructured").length;
  const declinedCasesCount = casesList.filter((c) => c.status === "Declined").length;
  const waitingDocsCount =
    casesList.length > 0
      ? casesList.filter(
        (c) =>
          !c.assessments?.CR_01 ||
          !c.assessments?.FI_02 ||
          !c.assessments?.FC_04
      ).length
      : completedCount < 3
        ? 1
        : 0;
  const attentionCount =
    casesList.length > 0
      ? casesList.filter(
        (c) =>
          c.status === "Pending" ||
          c.status === "In Review" ||
          /high/i.test(c.assessments?.CR_01?.summary_label || "")
      ).length
      : 1;

  const completedLabels = [
    loanCase.creditRisk ? "Credit Risk" : null,
    loanCase.financialInclusion ? "Inclusion" : null,
    loanCase.financialWellbeing ? "Well-being" : null,
  ].filter((x): x is string => Boolean(x));

  const formatTwoDigits = (n: number) => String(n).padStart(2, "0");

  function jumpToPendingQueue() {
    setStatusFilter("Pending");
    document.getElementById("loan-queue")?.scrollIntoView({ behavior: "smooth" });
  }

  const [searchParams] = useSearchParams();
  const activeSection = searchParams.get("section");
  const [now, setNow] = useState<Date>(() => new Date());

  useEffect(() => {
    const timer = window.setInterval(() => setNow(new Date()), 60_000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    if (activeSection === "decisions" || activeSection === "history") {
      document.getElementById("loan-queue")?.scrollIntoView({ behavior: "smooth" });
    }
  }, [activeSection]);

  const { greeting: timeGreeting, subtitle: timeSubtitle } = getTimeGreeting(now);
  const formattedLocalTime = now.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
  });
  const formattedLocalDate = now.toLocaleDateString([], {
    weekday: "short",
    month: "short",
    day: "numeric",
  });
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

  if (activeSection === "profiles") {
    return (
      <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        <ApplicantProfilesSection
          activeReference={loanCase.applicantReference}
          onSelectApplicant={setApplicantReference}
        />
      </div>
    );
  }

  if (activeSection === "settings") {
    return (
      <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        <SettingsSection />
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6 lg:px-8">
      {/* Greeting Header */}
      <div className="dashboard-banner rounded-2xl border border-sky-200/80 bg-gradient-to-r from-white via-sky-50/70 to-blue-50/80 px-6 py-6 shadow-sm sm:px-7">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-1.5 rounded-full border border-sky-200 bg-white/80 px-3 py-1 text-[11px] font-semibold text-slate-600 dark:border-sky-400/30 dark:bg-slate-900/80 dark:text-sky-100">
              <Clock className="h-3.5 w-3.5 text-blue-600 dark:text-sky-400" />
              <span>
                {formattedLocalTime} · {formattedLocalDate}
              </span>
            </div>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
              {timeGreeting}, {officerName} <span aria-hidden="true">👋</span>
            </h1>
            <p className="text-sm text-slate-600">{timeSubtitle}</p>
          </div>
          <Link
            to="/applicant-assessment?flow=assessment"
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-blue-700 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-800 shrink-0"
          >
            Start Loan Assessment
            <ArrowRight className="h-4 w-4" />
          </Link>
        </div>
      </div>

      {/* Bank Officer Portfolio KPI Strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
        <MetricCard
          variant="banking"
          label="Total Applications"
          value={formatTwoDigits(totalApplicationsCount)}
          subtext={casesList.length > 0 ? "In loan portfolio" : "Active draft case"}
          tone="indigo"
        />
        <MetricCard
          variant="banking"
          label="Pending Applications"
          value={casesList.length > 0 ? formatTwoDigits(pendingCasesCount) : "01"}
          subtext="Awaiting initial review"
          tone="amber"
          onClick={dbStatus?.connected ? jumpToPendingQueue : undefined}
        />
        <MetricCard
          variant="banking"
          label="Under Review"
          value={formatTwoDigits(underReviewCount)}
          subtext={`${completedCount}/3 checks on active`}
          tone="sky"
        />
        <MetricCard
          variant="banking"
          label="Approved / Declined"
          value={`${approvedCasesCount} / ${declinedCasesCount}`}
          subtext={`${adjustedCasesCount} restructured`}
          tone="emerald"
        />
        <MetricCard
          variant="banking"
          label="Waiting Documents"
          value={formatTwoDigits(waitingDocsCount)}
          subtext="Pending verification"
          tone="amber"
        />
        <MetricCard
          variant="banking"
          label="Requiring Attention"
          value={formatTwoDigits(attentionCount)}
          subtext="Priority officer review"
          tone="rose"
        />
      </div>

      {/* Portfolio Trends, Follow-up Tasks, Attention & Recent Applications */}
      <LoanOperationsOverview
        casesList={casesList}
        activeReference={loanCase.applicantReference}
        onSelectCase={selectCase}
      />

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
      <section className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm space-y-6 sm:p-7">
        <div className="flex flex-col gap-4 border-b border-sky-100 pb-5 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
              Active Loan Case · {completedCount}/3 Assessment Steps Completed
            </div>
            <h2 className="mt-2 text-xl font-bold text-slate-900">
              Loan Application Dossier ({loanCase.applicantReference})
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Complete each assessment step below—results sync here for your final underwriting decision.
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
                    className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${loanCase.creditRisk.recommendation === "YES"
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
                    Risk {(loanCase.creditRisk.probability * 100).toFixed(1)}%
                  </div>
                  <div>
                    Rating: <strong>{loanCase.creditRisk.riskCategory}</strong>
                  </div>
                  <div className="text-[11px] text-slate-500">
                    Loan: {loanCase.creditRisk.requestedCredit.toLocaleString()} · Updated{" "}
                    {loanCase.creditRisk.updatedAt}
                  </div>
                </div>
              ) : (
                <p className="mt-3 text-xs text-slate-500">
                  Evaluate repayment capacity, affordability ratios, and applicant credit risk.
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
                <div className="text-sm font-bold text-slate-900">Macroeconomic Context</div>
                <p>
                  External market and sector conditions reference for underwriting review.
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
                  Approve with Adjusted Terms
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
                className="w-full rounded-xl bg-blue-700 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-800"
              >
                Save Decision
              </button>
            </div>
          </div>
          {completedCount < 3 && (
            <div className="flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50/80 px-3 py-2 text-xs text-amber-900">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600" />
              <span>
                Partial assessment ({completedCount}/3 steps completed). Complete remaining steps for full supporting context.
              </span>
            </div>
          )}
          {savedNotice && (
            <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs font-semibold text-emerald-800">
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
              <span>
                Officer decision saved to active loan case {loanCase.applicantReference}.
              </span>
            </div>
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

      {/* POSTGRESQL LOAN APPLICATIONS QUEUE */}
      {dbStatus?.connected && (
        <section
          id="loan-queue"
          className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm space-y-4 sm:p-7"
        >
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-lg font-bold text-slate-900">
                Loan Applications Queue
              </h2>
              <p className="text-xs text-slate-500">
                Select an application to load saved assessment details and underwriting history.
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
                disabled={queueRefreshing}
                onClick={async () => {
                  setQueueRefreshing(true);
                  try {
                    await refreshDatabaseState();
                  } finally {
                    setQueueRefreshing(false);
                  }
                }}
                className="rounded-xl border border-sky-200 bg-white p-2 text-blue-700 hover:bg-sky-50 disabled:opacity-60"
                title="Refresh queue"
              >
                {queueRefreshing ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <RefreshCw className="h-3.5 w-3.5" />
                )}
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
                {queueRefreshing ? (
                  <tr>
                    <td colSpan={8} className="px-4 py-8 text-center text-slate-500">
                      <span className="inline-flex items-center gap-2">
                        <Loader2 className="h-4 w-4 animate-spin text-blue-600" />
                        Refreshing loan applications queue...
                      </span>
                    </td>
                  </tr>
                ) : filteredCases.length === 0 ? (
                  <tr>
                    <td colSpan={8} className="px-4 py-8 text-center text-slate-500">
                      {casesList.length === 0
                        ? 'No loan applications recorded yet. Click "Start Loan Assessment" above to begin.'
                        : "No loan applications match your search or status filter."}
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
      )}

      {/* Officer Loan Approval Checklist */}
      <section className="dashboard-banner rounded-2xl border border-sky-200/80 bg-gradient-to-br from-white via-sky-50/60 to-blue-50/70 p-6 shadow-sm sm:p-7">
        <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-2xl space-y-3">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-200 bg-sky-100/80 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
              Underwriting Sign-Off Checklist
            </span>
            <h3 className="text-lg font-bold text-slate-900">
              Recommended Steps Before Final Loan Decision
            </h3>
            <div className="space-y-2 pt-1">
              {APPROVAL_CHECKLIST.map((step, i) => (
                <div key={step} className="flex items-start gap-2.5 text-sm text-slate-700">
                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-blue-700 text-[11px] font-bold text-white mt-0.5">
                    {i + 1}
                  </span>
                  <span>{step}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="flex flex-col gap-2.5 shrink-0">
            <Link
              to="/applicant-assessment?flow=assessment"
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-blue-700 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-800"
            >
              Start Loan Assessment
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              to="/financial-wellbeing"
              className="inline-flex items-center justify-center gap-2 rounded-xl border border-sky-200 bg-white px-5 py-2.5 text-sm font-semibold text-blue-700 hover:bg-sky-50"
            >
              Open Well-being Support
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}

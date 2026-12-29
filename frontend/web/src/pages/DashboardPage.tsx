import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  Database,
  Download,
  History,
  Landmark,
  Loader2,
  Plus,
  RefreshCw,
  Search,
  X,
} from "lucide-react";
import { formatGreetingName, useAuth } from "../context/AuthContext";
import { OfficerDecisionRecord, useLoanCase } from "../context/LoanCaseContext";
import { apiPost } from "../api/client";
import ApplicantProfilesSection from "../components/ApplicantProfilesSection";
import DecisionViewsSection, {
  exportFullUnderwritingDossier,
} from "../components/DecisionViewsSection";
import LoanCalculatorSection from "../components/LoanCalculatorSection";
import LoanOperationsOverview from "../components/LoanOperationsOverview";
import MetricCard from "../components/MetricCard";
import PasswordInput from "../components/PasswordInput";
import SettingsSection from "../components/SettingsSection";
import {
  formatCurrencyAmount,
  formatOfficerDate,
  getSlaDaysPending,
  loadCaseDocuments,
  loadOfficerPreferences,
  loadUnderwritingChecklist,
  saveUnderwritingChecklist,
} from "../utils/officerSettings";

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

const DECISION_REASONS = [
  "Strong Repayment & Credit Profile",
  "Verified Income & Collateral",
  "Approved with Restructuring / Tenure Adjustment",
  "High Debt-to-Income / Default Risk",
  "Incomplete Documentation / Verification Pending",
  "Other (See Underwriting Remarks)",
];

const APPROVAL_CHECKLIST = [
  "Verify applicant identity, income documentation, and collateral records",
  "Review applicant default risk assessment against bank lending policy",
  "Check debt-service ratio and monthly installment affordability",
  "Review financial inclusion profile, saving habits, and resilience indicators",
  "Record final lending decision and archive audit remarks",
];

export default function DashboardPage() {
  const navigate = useNavigate();
  const { user, isAdmin } = useAuth();
  const {
    loanCase,
    dbStatus,
    casesList,
    refreshDatabaseState,
    setApplicantReference,
    createNewCase,
    selectCase,
    saveOfficerDecision,
    cancelLoanCase,
  } = useLoanCase();
  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("All");
  const [decisionStatus, setDecisionStatus] = useState<OfficerDecisionRecord["status"]>(
    loanCase.officerDecision?.status || "Pending"
  );
  const [decisionReason, setDecisionReason] = useState<string>(DECISION_REASONS[0]);
  const [decisionConditions, setDecisionConditions] = useState<string>("");
  const [decisionNotes, setDecisionNotes] = useState(loanCase.officerDecision?.notes || "");
  const [checklistChecked, setChecklistChecked] = useState<number[]>(() =>
    loadUnderwritingChecklist(loanCase.applicantReference)
  );
  const [savedNotice, setSavedNotice] = useState(false);
  const [queueRefreshing, setQueueRefreshing] = useState(false);

  // New Loan Case Intake Modal state
  const [showIntakeModal, setShowIntakeModal] = useState(false);
  const [intakeRef, setIntakeRef] = useState(() => `APP-2026-${Math.floor(1000 + Math.random() * 9000)}`);
  const [intakeName, setIntakeName] = useState("");
  const [intakeSubmitting, setIntakeSubmitting] = useState(false);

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
    setDecisionStatus(loanCase.officerDecision?.status || "Pending");
    setDecisionNotes(loanCase.officerDecision?.notes || "");
    setChecklistChecked(loadUnderwritingChecklist(loanCase.applicantReference));
  }, [loanCase.applicantReference, loanCase.officerDecision]);

  const selectedCaseRecord = casesList.find(
    (c) => c.applicant_reference === loanCase.applicantReference
  );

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

  function jumpToQueueWithFilter(filter: string) {
    setStatusFilter(filter);
    document.getElementById("loan-queue")?.scrollIntoView({ behavior: "smooth" });
  }

  async function handleCreateIntakeCase(e: React.FormEvent) {
    e.preventDefault();
    if (!intakeRef.trim()) return;
    setIntakeSubmitting(true);
    try {
      await createNewCase(intakeRef.trim(), intakeName.trim() || undefined);
      setShowIntakeModal(false);
      setIntakeName("");
      setIntakeRef(`APP-2026-${Math.floor(1000 + Math.random() * 9000)}`);
      navigate("/applicant-assessment?flow=assessment");
    } finally {
      setIntakeSubmitting(false);
    }
  }

  const [searchParams] = useSearchParams();
  const activeSection = searchParams.get("section");
  const prefs = loadOfficerPreferences();
  const [now, setNow] = useState<Date>(() => new Date());

  useEffect(() => {
    const timer = window.setInterval(() => setNow(new Date()), 60_000);
    return () => window.clearInterval(timer);
  }, []);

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
    const matchesStatus =
      statusFilter === "All"
        ? true
        : statusFilter === "WaitingDocs"
        ? !c.assessments?.CR_01 || !c.assessments?.FI_02 || !c.assessments?.FC_04
        : statusFilter === "Attention"
        ? c.status === "Pending" ||
          c.status === "In Review" ||
          /high/i.test(c.assessments?.CR_01?.summary_label || "")
        : c.status === statusFilter;
    const q = searchQuery.trim().toLowerCase();
    const matchesQuery =
      !q ||
      c.applicant_reference.toLowerCase().includes(q) ||
      (c.applicant_name || "").toLowerCase().includes(q);
    return matchesStatus && matchesQuery;
  });

  function toggleChecklistStep(index: number) {
    setChecklistChecked((prev) => {
      const next = prev.includes(index)
        ? prev.filter((i) => i !== index)
        : [...prev, index];
      saveUnderwritingChecklist(loanCase.applicantReference, next);
      return next;
    });
  }

  async function handleSaveDecision(e: React.FormEvent) {
    e.preventDefault();
    const parts = [
      decisionReason ? `Reason: ${decisionReason}` : null,
      decisionConditions.trim() ? `Conditions: ${decisionConditions.trim()}` : null,
      decisionNotes.trim() ? `Remarks: ${decisionNotes.trim()}` : null,
    ].filter(Boolean);
    await saveOfficerDecision(decisionStatus, parts.join(" | "));
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 3000);
  }

  if (activeSection === "profiles") {
    return (
      <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        <ApplicantProfilesSection
          activeReference={loanCase.applicantReference}
          casesList={casesList}
          currencyFormat={prefs.currencyFormat}
          onSelectApplicant={setApplicantReference}
        />
      </div>
    );
  }

  if (activeSection === "decisions" || activeSection === "reports" || activeSection === "history") {
    return (
      <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        <DecisionViewsSection
          mode={activeSection}
          loanCase={loanCase}
          casesList={casesList}
          decisionHistory={loanCase.decisionHistory}
          auditLogs={loanCase.auditLogs}
          prefs={prefs}
          onSelectCase={selectCase}
        />
      </div>
    );
  }

  if (activeSection === "calculator") {
    return (
      <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        <LoanCalculatorSection loanCase={loanCase} prefs={prefs} />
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
          subtext={casesList.length > 0 ? "Click to show all" : "Active draft case"}
          tone="indigo"
          onClick={dbStatus?.connected ? () => jumpToQueueWithFilter("All") : undefined}
        />
        <MetricCard
          variant="banking"
          label="Pending Applications"
          value={casesList.length > 0 ? formatTwoDigits(pendingCasesCount) : "01"}
          subtext="Awaiting initial review"
          tone="amber"
          onClick={dbStatus?.connected ? () => jumpToQueueWithFilter("Pending") : undefined}
        />
        <MetricCard
          variant="banking"
          label="Under Review"
          value={formatTwoDigits(underReviewCount)}
          subtext={`${completedCount}/3 checks on active`}
          tone="sky"
          onClick={dbStatus?.connected ? () => jumpToQueueWithFilter("In Review") : undefined}
        />
        <MetricCard
          variant="banking"
          label="Approved / Declined"
          value={`${approvedCasesCount} / ${declinedCasesCount}`}
          subtext={`${adjustedCasesCount} restructured`}
          tone="emerald"
          onClick={dbStatus?.connected ? () => jumpToQueueWithFilter("Approved") : undefined}
        />
        <MetricCard
          variant="banking"
          label="Waiting Documents"
          value={formatTwoDigits(waitingDocsCount)}
          subtext="Pending verification"
          tone="amber"
          onClick={dbStatus?.connected ? () => jumpToQueueWithFilter("WaitingDocs") : undefined}
        />
        <MetricCard
          variant="banking"
          label="Requiring Attention"
          value={formatTwoDigits(attentionCount)}
          subtext="Priority officer review"
          tone="rose"
          onClick={dbStatus?.connected ? () => jumpToQueueWithFilter("Attention") : undefined}
        />
      </div>

      {/* Portfolio Trends, Follow-up Tasks, Attention & Recent Applications */}
      <LoanOperationsOverview
        casesList={casesList}
        activeReference={loanCase.applicantReference}
        prefs={prefs}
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
              Loan Application Dossier ({loanCase.applicantReference}
              {selectedCaseRecord?.applicant_name ? ` · ${selectedCaseRecord.applicant_name}` : ""})
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              {selectedCaseRecord
                ? `Status: ${selectedCaseRecord.status} · Requested: ${formatCurrencyAmount(
                    selectedCaseRecord.requested_amount,
                    prefs.currencyFormat
                  )} · Updated ${formatOfficerDate(selectedCaseRecord.updated_at, prefs.dateFormat)}`
                : "Select any application from the queue below or create a new case to sync results here."}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Link
              to="/integrated-assessment"
              className="inline-flex items-center gap-1.5 rounded-xl border border-blue-200 bg-blue-50 px-3.5 py-2 text-xs font-bold text-blue-800 hover:bg-blue-100"
            >
              Integrated Report
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
            <button
              type="button"
              onClick={() => setShowIntakeModal(true)}
              className="inline-flex items-center gap-1.5 rounded-xl bg-blue-700 px-3.5 py-2 text-xs font-bold text-white hover:bg-blue-800"
            >
              <Plus className="h-3.5 w-3.5" />
              New Case
            </button>
            <button
              type="button"
              onClick={() =>
                exportFullUnderwritingDossier(
                  loanCase,
                  loadCaseDocuments(loanCase.applicantReference),
                  prefs
                )
              }
              className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-white px-3.5 py-2 text-xs font-bold text-blue-700 hover:bg-sky-50"
            >
              <Download className="h-3.5 w-3.5" />
              Export Dossier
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
              to={`/assessments/${encodeURIComponent(loanCase.applicantReference)}/component-02`}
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
            <div className="md:col-span-4 space-y-1">
              <label className="block text-[11px] font-semibold text-slate-600">
                Lending Decision
              </label>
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
            <div className="md:col-span-4 space-y-1">
              <label className="block text-[11px] font-semibold text-slate-600">
                Primary Decision Reason
              </label>
              <select
                value={decisionReason}
                onChange={(e) => setDecisionReason(e.target.value)}
                className="w-full rounded-xl border border-sky-200 bg-white px-3 py-2.5 text-xs font-semibold text-slate-800"
              >
                {DECISION_REASONS.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            </div>
            <div className="md:col-span-4 space-y-1">
              <label className="block text-[11px] font-semibold text-slate-600">
                Conditions / Covenants (Optional)
              </label>
              <input
                type="text"
                value={decisionConditions}
                onChange={(e) => setDecisionConditions(e.target.value)}
                placeholder="e.g. Verify 3-month salary slips..."
                className="w-full rounded-xl border border-sky-200 bg-white px-3.5 py-2.5 text-xs text-slate-800"
              />
            </div>
          </div>

          <div className="grid gap-3 md:grid-cols-12 items-end">
            <div className="md:col-span-10 space-y-1">
              <label className="block text-[11px] font-semibold text-slate-600">
                Underwriting Remarks
              </label>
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
          <div
            className={`grid gap-4 pt-2 ${
              loanCase.decisionHistory.length > 0 && loanCase.auditLogs.length > 0
                ? "lg:grid-cols-2"
                : ""
            }`}
          >
            {loanCase.decisionHistory.length > 0 ? (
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
            ) : (
              <div className="flex items-center gap-2 rounded-xl border border-dashed border-sky-200 bg-sky-50/30 px-4 py-3 text-xs text-slate-500">
                <History className="h-4 w-4 text-sky-500 shrink-0" />
                <span>
                  No underwriting decisions recorded yet for{" "}
                  <strong className="text-slate-700">{loanCase.applicantReference}</strong>.
                </span>
              </div>
            )}

            {loanCase.auditLogs.length > 0 && (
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
            )}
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
                {[
                  { value: "All", label: "All" },
                  { value: "Pending", label: "Pending" },
                  { value: "In Review", label: "In Review" },
                  { value: "Approved", label: "Approved" },
                  { value: "Restructured", label: "Restructured" },
                  { value: "Declined", label: "Declined" },
                  { value: "WaitingDocs", label: "Waiting Docs" },
                  { value: "Attention", label: "Needs Attention" },
                ].map((s) => (
                  <option key={s.value} value={s.value}>
                    {s.label}
                  </option>
                ))}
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
                    const sla = getSlaDaysPending(c.updated_at);
                    const cellPad = prefs.compactQueueRows ? "px-4 py-2" : "px-4 py-3";
                    return (
                      <tr
                        key={c.case_id}
                        className={active ? "bg-sky-50/70" : "hover:bg-slate-50"}
                      >
                        <td className={`${cellPad} font-bold text-slate-900`}>
                          <div className="flex items-center gap-2">
                            <span>{c.applicant_reference}</span>
                            <span
                              className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                                sla.tone === "urgent"
                                  ? "bg-rose-100 text-rose-700"
                                  : sla.tone === "warn"
                                  ? "bg-amber-100 text-amber-800"
                                  : "bg-slate-100 text-slate-600"
                              }`}
                            >
                              {sla.label}
                            </span>
                          </div>
                        </td>
                        <td className={cellPad}>
                          <span className="rounded-full bg-sky-100 px-2.5 py-0.5 text-[11px] font-bold text-blue-800">
                            {c.status}
                          </span>
                        </td>
                        <td className={`${cellPad} text-slate-700`}>
                          {formatCurrencyAmount(c.requested_amount, prefs.currencyFormat)}
                        </td>
                        <td className={`${cellPad} text-slate-700`}>
                          {c.assessments?.CR_01?.summary_label || "—"}
                        </td>
                        <td className={`${cellPad} text-slate-700`}>
                          {c.assessments?.FI_02?.summary_label || "—"}
                        </td>
                        <td className={`${cellPad} text-slate-700`}>
                          {c.assessments?.FC_04?.summary_label || "—"}
                        </td>
                        <td className={`${cellPad} text-slate-500`}>
                          {formatOfficerDate(c.updated_at, prefs.dateFormat)}
                        </td>
                        <td className={`${cellPad} text-right space-x-1.5 whitespace-nowrap`}>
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
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-200 bg-sky-100/80 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
                Underwriting Sign-Off Checklist · {loanCase.applicantReference}
              </span>
              <span className="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-bold text-blue-700 border border-sky-200">
                {checklistChecked.length} / {APPROVAL_CHECKLIST.length} Verified
              </span>
            </div>
            <h3 className="text-lg font-bold text-slate-900">
              Recommended Steps Before Final Loan Decision
            </h3>
            <div className="space-y-2 pt-1">
              {APPROVAL_CHECKLIST.map((step, i) => {
                const checked = checklistChecked.includes(i);
                return (
                  <label
                    key={step}
                    className="flex cursor-pointer items-start gap-2.5 rounded-xl border border-transparent px-2 py-1.5 text-sm transition hover:border-sky-200 hover:bg-white/70"
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleChecklistStep(i)}
                      className="mt-1 h-4 w-4 rounded border-sky-300 text-blue-700 focus:ring-blue-600"
                    />
                    <span className={checked ? "line-through text-slate-400" : "text-slate-700"}>
                      {step}
                    </span>
                  </label>
                );
              })}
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
      {/* New Loan Case Intake Modal */}
      {showIntakeModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4 backdrop-blur-sm">
          <div className="w-full max-w-md rounded-2xl border border-sky-200 bg-white p-6 shadow-xl space-y-4">
            <div className="flex items-center justify-between border-b border-sky-100 pb-3">
              <div>
                <h3 className="text-base font-bold text-slate-900">New Loan Application Case</h3>
                <p className="text-xs text-slate-500">
                  Register borrower details before starting Step 1 Credit Risk screening.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowIntakeModal(false)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <form onSubmit={handleCreateIntakeCase} className="space-y-3 text-xs">
              <div className="space-y-1">
                <label className="block font-semibold text-slate-700">Case Reference ID *</label>
                <input
                  type="text"
                  required
                  value={intakeRef}
                  onChange={(e) => setIntakeRef(e.target.value)}
                  className="w-full rounded-xl border border-sky-200 bg-slate-50 px-3 py-2 font-mono font-semibold text-slate-900 focus:border-blue-600 focus:bg-white focus:outline-none"
                />
              </div>

              <div className="space-y-1">
                <label className="block font-semibold text-slate-700">Applicant Full Name</label>
                <input
                  type="text"
                  value={intakeName}
                  onChange={(e) => setIntakeName(e.target.value)}
                  placeholder="e.g. Kasun Perera"
                  className="w-full rounded-xl border border-sky-200 bg-slate-50 px-3 py-2 text-slate-900 focus:border-blue-600 focus:bg-white focus:outline-none"
                />
              </div>

              <div className="flex items-center justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setShowIntakeModal(false)}
                  className="rounded-xl border border-slate-200 bg-white px-4 py-2 font-semibold text-slate-700 hover:bg-slate-50"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={intakeSubmitting}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-blue-700 px-4 py-2 font-semibold text-white hover:bg-blue-800 disabled:opacity-60"
                >
                  {intakeSubmitting ? "Creating..." : "Create & Start Screening"}
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}

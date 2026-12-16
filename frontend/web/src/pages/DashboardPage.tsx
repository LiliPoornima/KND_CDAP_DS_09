import { useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  BarChart3,
  Briefcase,
  CheckCircle2,
  ClipboardCheck,
  FileCheck2,
  Globe,
  Landmark,
  RotateCcw,
  Scale,
  ShieldCheck,
  Sliders,
  Smartphone,
  Sparkles,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { OfficerDecisionRecord, useLoanCase } from "../context/LoanCaseContext";
import MetricCard from "../components/MetricCard";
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
  const { user } = useAuth();
  const { loanCase, setApplicantReference, saveOfficerDecision, resetLoanCase } = useLoanCase();
  const [refInput, setRefInput] = useState(loanCase.applicantReference);
  const [decisionStatus, setDecisionStatus] = useState<OfficerDecisionRecord["status"]>(
    loanCase.officerDecision?.status || "Pending"
  );
  const [decisionNotes, setDecisionNotes] = useState(loanCase.officerDecision?.notes || "");
  const [savedNotice, setSavedNotice] = useState(false);

  const completedCount = [
    loanCase.creditRisk,
    loanCase.financialInclusion,
    loanCase.financialWellbeing,
  ].filter(Boolean).length;

  function handleSaveDecision(e: React.FormEvent) {
    e.preventDefault();
    saveOfficerDecision(decisionStatus, decisionNotes);
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 3000);
  }

  return (
    <div className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6 lg:px-8">
      {/* Hero Banner - Light Blue Airy Gradient */}
      <div className="relative overflow-hidden rounded-3xl border border-sky-200/80 bg-gradient-to-r from-white via-sky-50 to-blue-100/75 px-6 py-7 shadow-sm sm:px-8">
        <div className="relative flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-3xl space-y-2.5">
            <div className="inline-flex items-center gap-2 rounded-full border border-sky-200 bg-sky-100/80 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-blue-800">
              <Landmark className="h-3.5 w-3.5 text-blue-600" />
              Loan Approval Decision-Support Dashboard
            </div>
            <h1 className="text-2xl font-extrabold tracking-tight text-slate-900 sm:text-3xl">
              Welcome{user?.officerId ? `, Officer ${user.officerId}` : " to the Officer Workspace"}
            </h1>
            <p className="text-sm leading-relaxed text-slate-600 sm:text-base">
              Use this workspace to evaluate loan applications across credit risk, financial
              inclusion, financial well-being, and governance benchmarks—supporting transparent,
              policy-aligned lending decisions.
            </p>
          </div>
          <div className="flex flex-wrap gap-3 shrink-0">
            <Link
              to="/applicant-assessment"
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-5 py-3 text-sm font-bold text-white shadow-md shadow-blue-600/20 transition hover:from-blue-800 hover:to-sky-600"
            >
              Start Loan Assessment
              <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Core Objective"
          value="Loan Approval Support"
          subtext="Evidence-backed officer screening"
          tone="blue"
          icon={<FileCheck2 className="h-4 w-4" />}
        />
        <MetricCard
          label="Explainability"
          value="SHAP + Recourse"
          subtext="Clear drivers for every decision"
          tone="sky"
          icon={<Sparkles className="h-4 w-4" />}
        />
        <MetricCard
          label="Integrated Modules"
          value="4 Perspectives"
          subtext="Credit · Inclusion · Market · Well-being"
          tone="blue"
          icon={<BarChart3 className="h-4 w-4" />}
        />
        <MetricCard
          label="Decision Policy"
          value="Human-Led"
          subtext="No automated approvals or rejections"
          tone="sky"
          icon={<ShieldCheck className="h-4 w-4" />}
        />
      </div>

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
            <div className="flex flex-col justify-between rounded-2xl border border-sky-100 bg-gradient-to-br from-white to-sky-50/70 p-4">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-bold uppercase tracking-wider text-blue-700">
                    01 · Credit Risk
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
                to="/applicant-assessment"
                className="mt-4 inline-flex items-center gap-1 text-xs font-bold text-blue-700 hover:underline"
              >
                {loanCase.creditRisk ? "Review / Re-run Screening" : "Run Credit Screening"}
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>

            {/* 02 Financial Inclusion */}
            <div className="flex flex-col justify-between rounded-2xl border border-sky-100 bg-gradient-to-br from-white to-sky-50/70 p-4">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-bold uppercase tracking-wider text-blue-700">
                    02 · Inclusion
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
                to="/financial-inclusion"
                className="mt-4 inline-flex items-center gap-1 text-xs font-bold text-blue-700 hover:underline"
              >
                {loanCase.financialInclusion ? "Review Inclusion Profile" : "Run Inclusion Check"}
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>

            {/* 03 Market Risk */}
            <div className="flex flex-col justify-between rounded-2xl border border-sky-100 bg-gradient-to-br from-white to-sky-50/70 p-4">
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
            <div className="flex flex-col justify-between rounded-2xl border border-sky-100 bg-gradient-to-br from-white to-sky-50/70 p-4">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-bold uppercase tracking-wider text-blue-700">
                    04 · Well-being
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
                to="/financial-wellbeing"
                className="mt-4 inline-flex items-center gap-1 text-xs font-bold text-blue-700 hover:underline"
              >
                {loanCase.financialWellbeing ? "Review Well-being" : "Run Well-being Check"}
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          </div>

          {/* Bank Officer Final Decision Record */}
          <form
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
        </section>
      </Reveal>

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
      <section className="rounded-3xl border border-sky-200/80 bg-gradient-to-br from-white via-sky-50/90 to-blue-100/60 p-6 shadow-sm sm:p-8">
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

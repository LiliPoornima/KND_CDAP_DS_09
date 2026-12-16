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
  Scale,
  ShieldCheck,
  Sliders,
  Smartphone,
  Sparkles,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";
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

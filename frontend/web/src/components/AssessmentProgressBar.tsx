import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AlertCircle, ArrowRight, Check, ChevronRight, XCircle } from "lucide-react";
import { useLoanCase } from "../context/LoanCaseContext";

interface AssessmentProgressBarProps {
  currentStep?: 1 | 2 | 3;
  step2CompletedOverride?: boolean;
}

export default function AssessmentProgressBar({
  currentStep,
  step2CompletedOverride,
}: AssessmentProgressBarProps) {
  const navigate = useNavigate();
  const { loanCase, cancelLoanCase } = useLoanCase();
  const [cancelling, setCancelling] = useState(false);

  const step1Done = Boolean(loanCase.creditRisk);
  const step2Done = step2CompletedOverride ?? Boolean(loanCase.financialInclusion);
  const step3Done = Boolean(loanCase.financialWellbeing);

  const steps = [
    {
      step: 1 as const,
      label: "Step 1",
      title: "Applicant Credit Risk Assessment",
      roleTag: "Primary Approval Driver",
      completed: step1Done,
      to: "/applicant-assessment?flow=assessment",
    },
    {
      step: 2 as const,
      label: "Step 2",
      title: "Financial Inclusion Profiling & Gap Analytics",
      roleTag: "Additional Support",
      completed: step2Done,
      to: `/assessments/${encodeURIComponent(loanCase.applicantReference)}/component-02`,
    },
    {
      step: 3 as const,
      label: "Step 3",
      title: "Explainable Financial Well-being Assessment",
      roleTag: "Additional Support",
      completed: step3Done,
      to: "/financial-wellbeing?flow=assessment",
    },
  ];

  const completedCount = steps.filter((s) => s.completed).length;
  const percent = Math.round((completedCount / steps.length) * 100);

  async function handleCancelIncomplete() {
    const confirmed = window.confirm(
      `Cancel incomplete loan assessment for ${loanCase.applicantReference}? This will clear partial progress.`
    );
    if (!confirmed) return;
    setCancelling(true);
    try {
      await cancelLoanCase(loanCase.applicantReference);
      navigate("/dashboard");
    } finally {
      setCancelling(false);
    }
  }

  return (
    <div className="rounded-3xl border border-sky-200/80 bg-white p-5 shadow-sm space-y-4">
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-sky-100 pb-3.5">
        <div className="space-y-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded-full bg-sky-100 px-2.5 py-0.5 text-[11px] font-bold text-blue-800">
              Loan Case: {loanCase.applicantReference}
            </span>
            <span className="text-xs font-bold text-slate-800">
              3-Step Loan Assessment Progress
            </span>
          </div>
          <p className="text-[11px] text-slate-500">
            Step 1 directly drives loan approval · Steps 2 &amp; 3 provide additional supporting
            context.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="text-right">
            <div className="text-xs font-bold text-slate-800">
              {completedCount} of 3 Completed ({percent}%)
            </div>
            <div className="mt-1 h-2 w-36 overflow-hidden rounded-full bg-sky-100">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  completedCount === 3
                    ? "bg-emerald-500"
                    : "bg-gradient-to-r from-blue-600 to-sky-400"
                }`}
                style={{ width: `${percent}%` }}
              />
            </div>
          </div>

          {completedCount < 3 && (
            <button
              type="button"
              disabled={cancelling}
              onClick={handleCancelIncomplete}
              className="inline-flex items-center gap-1 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-bold text-rose-700 hover:bg-rose-100 disabled:opacity-60"
            >
              <XCircle className="h-3.5 w-3.5" />
              {cancelling ? "Cancelling..." : "Cancel"}
            </button>
          )}

          {step1Done && (
            <Link
              to="/dashboard#decision"
              className={`inline-flex items-center gap-1 rounded-xl px-3 py-2 text-xs font-bold text-white shadow-sm transition ${
                completedCount === 3
                  ? "bg-emerald-600 hover:bg-emerald-700"
                  : "bg-blue-700 hover:bg-blue-800"
              }`}
            >
              {completedCount === 3 ? "Finalize Decision" : "View Dossier"}
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          )}
        </div>
      </div>

      {/* Horizontal 3-Step Track */}
      <div className="grid gap-4 md:grid-cols-3">
        {steps.map((s, idx) => {
          const isCurrent = currentStep === s.step;
          const statusLabel = s.completed
            ? "Completed"
            : isCurrent
            ? "In Progress"
            : "Pending";
          const nextStep = steps[idx + 1];
          const connectorDone = s.completed;
          const connectorActive = !s.completed && isCurrent && Boolean(nextStep);

          return (
            <Link
              key={s.step}
              to={s.to}
              className={`group relative flex flex-col justify-between rounded-2xl border p-3.5 transition ${
                isCurrent
                  ? "border-blue-400 bg-sky-50/70 shadow-sm"
                  : s.completed
                  ? "border-emerald-200 bg-emerald-50/40 hover:border-emerald-300"
                  : "border-sky-100 bg-slate-50/50 hover:border-sky-200 hover:bg-sky-50/40"
              }`}
            >
              {/* Node + Line Connector */}
              <div className="flex items-center gap-2">
                <div
                  className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-xs font-extrabold transition ${
                    s.completed
                      ? "bg-emerald-500 text-white shadow-sm"
                      : isCurrent
                      ? "bg-blue-600 text-white ring-4 ring-blue-100"
                      : "bg-blue-600/85 text-white"
                  }`}
                >
                  {s.completed ? <Check className="h-4 w-4 stroke-[2.75]" /> : s.step}
                </div>

                {idx < steps.length - 1 ? (
                  <div
                    className={`h-1 flex-1 rounded-full transition-colors ${
                      connectorDone
                        ? "bg-emerald-500"
                        : connectorActive
                        ? "bg-blue-500"
                        : "bg-blue-200"
                    }`}
                  />
                ) : (
                  <div className="h-1 flex-1 rounded-full bg-transparent" />
                )}

                {idx < steps.length - 1 && (
                  <ChevronRight className="hidden md:block h-4 w-4 shrink-0 text-slate-400" />
                )}
              </div>

              {/* Step Text */}
              <div className="mt-3 space-y-1">
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <span
                    className={`text-[11px] font-bold uppercase tracking-wider ${
                      s.completed ? "text-emerald-600" : "text-blue-700"
                    }`}
                  >
                    {s.label}
                  </span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                      s.step === 1
                        ? "bg-blue-100 text-blue-800"
                        : "bg-sky-100 text-sky-800"
                    }`}
                  >
                    {s.roleTag}
                  </span>
                </div>

                <div className="text-xs font-bold leading-snug text-slate-900 group-hover:text-blue-700">
                  {s.title}
                </div>

                <div
                  className={`text-[11px] font-bold ${
                    s.completed
                      ? "text-emerald-600"
                      : isCurrent
                      ? "text-blue-700"
                      : "text-blue-600/80"
                  }`}
                >
                  {statusLabel}
                </div>
              </div>
            </Link>
          );
        })}
      </div>

      {/* Step Dependency Guidance */}
      {currentStep && currentStep > 1 && !step1Done && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
          <div className="flex items-start gap-2">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            <span>
              <strong>Complete Step 1 First:</strong> Applicant Credit Risk Assessment is the primary
              driver for loan approval decisions. Complete Step 1 for{" "}
              <strong>{loanCase.applicantReference}</strong> before relying on supporting steps.
            </span>
          </div>
          <Link
            to="/applicant-assessment?flow=assessment"
            className="inline-flex items-center gap-1 rounded-xl bg-blue-700 px-3 py-1.5 font-bold text-white hover:bg-blue-800"
          >
            Go to Step 1
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      )}

      {currentStep === 1 && step1Done && (!step2Done || !step3Done) && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-sky-200 bg-sky-50 px-4 py-3 text-xs text-blue-900">
          <span>
            <strong>Step 1 Complete — Reminder:</strong> Proceed to the remaining{" "}
            {!step2Done && !step3Done
              ? "2 supporting assessments (Step 2: Financial Inclusion & Step 3: Financial Well-being)"
              : !step2Done
              ? "supporting assessment (Step 2: Financial Inclusion Profiling)"
              : "supporting assessment (Step 3: Financial Well-being)"}{" "}
            for full lending context.
          </span>
          <Link
            to={!step2Done ? "/financial-inclusion?flow=assessment" : "/financial-wellbeing?flow=assessment"}
            className="inline-flex items-center gap-1 rounded-xl bg-blue-700 px-3 py-1.5 font-bold text-white hover:bg-blue-800"
          >
            {!step2Done ? "Move to Step 2" : "Move to Step 3"}
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      )}

      {currentStep === 3 && step1Done && !step2Done && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-sky-200 bg-sky-50 px-4 py-3 text-xs text-blue-900">
          <span>
            <strong>Step 2 Pending:</strong> Financial Inclusion Profiling &amp; Gap Analytics has
            not been completed yet for <strong>{loanCase.applicantReference}</strong>.
          </span>
          <Link
            to="/financial-inclusion?flow=assessment"
            className="inline-flex items-center gap-1 rounded-xl border border-sky-300 bg-white px-3 py-1.5 font-bold text-blue-700 hover:bg-sky-100"
          >
            Complete Step 2
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      )}
    </div>
  );
}

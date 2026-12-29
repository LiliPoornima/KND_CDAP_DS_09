import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  CheckCircle2,
  ClipboardCheck,
  Download,
  FileCheck2,
  FileText,
  History,
  Search,
} from "lucide-react";
import {
  AuditLogEntry,
  DecisionHistoryEntry,
  LoanCaseListItem,
  LoanCaseState,
} from "../context/LoanCaseContext";
import {
  CaseDocumentItem,
  DocStatus,
  formatCurrencyAmount,
  formatOfficerDate,
  loadCaseDocuments,
  OfficerPreferences,
  saveCaseDocuments,
} from "../utils/officerSettings";

interface DecisionViewsSectionProps {
  mode: "decisions" | "reports" | "history";
  loanCase: LoanCaseState;
  casesList: LoanCaseListItem[];
  decisionHistory: DecisionHistoryEntry[];
  auditLogs: AuditLogEntry[];
  prefs: OfficerPreferences;
  onSelectCase: (ref: string) => void;
}

export function exportFullUnderwritingDossier(
  loanCase: LoanCaseState,
  docs: CaseDocumentItem[],
  prefs: OfficerPreferences
) {
  const lines = [
    "================================================================",
    "FINSIGHT AI - BANK OFFICER UNDERWRITING DOSSIER",
    "================================================================",
    `Case Reference   : ${loanCase.applicantReference}`,
    `Generated Date   : ${formatOfficerDate(new Date(), prefs.dateFormat)}`,
    `Currency Format  : ${prefs.currencyFormat}`,
    "",
    "--- STEP 1: CREDIT RISK ASSESSMENT (PRIMARY APPROVAL DRIVER) ---",
    loanCase.creditRisk
      ? [
          `Risk Category    : ${loanCase.creditRisk.riskCategory}`,
          `Default Prob     : ${(loanCase.creditRisk.probability * 100).toFixed(1)}% (Threshold ${(loanCase.creditRisk.threshold * 100).toFixed(1)}%)`,
          `Recommendation   : ${loanCase.creditRisk.recommendation}`,
          `Requested Credit : ${formatCurrencyAmount(loanCase.creditRisk.requestedCredit, prefs.currencyFormat)}`,
          `Annual Income    : ${formatCurrencyAmount(loanCase.creditRisk.income, prefs.currencyFormat)}`,
          `Annual Annuity   : ${formatCurrencyAmount(loanCase.creditRisk.annuity, prefs.currencyFormat)}`,
        ].join("\n")
      : "Status           : Not screened yet",
    "",
    "--- STEP 2: FINANCIAL INCLUSION PROFILING (SUPPORTING) ---",
    loanCase.financialInclusion
      ? [
          `Profile Segment  : ${loanCase.financialInclusion.profileName} (Cluster ${loanCase.financialInclusion.clusterId})`,
          `Suggested Actions: ${loanCase.financialInclusion.suggestedActionsCount}`,
        ].join("\n")
      : "Status           : Not completed yet",
    "",
    "--- STEP 3: FINANCIAL WELL-BEING ASSESSMENT (SUPPORTING) ---",
    loanCase.financialWellbeing
      ? [
          `Well-being Class : ${loanCase.financialWellbeing.predictedClass}`,
          `Confidence       : ${(loanCase.financialWellbeing.confidence * 100).toFixed(1)}%`,
          `Strengths / Gaps : ${loanCase.financialWellbeing.strengthCount} strengths / ${loanCase.financialWellbeing.gapCount} gaps`,
        ].join("\n")
      : "Status           : Not completed yet",
    "",
    "--- DOCUMENT VERIFICATION CHECKLIST ---",
    ...docs.map((d) => `[${d.status.toUpperCase()}] ${d.label}`),
    "",
    "--- OFFICER LENDING DECISION ---",
    `Decision Status  : ${loanCase.officerDecision?.status || "Pending"}`,
    `Officer Notes    : ${loanCase.officerDecision?.notes || "None recorded"}`,
    "================================================================",
  ];

  const blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `Underwriting_Dossier_${loanCase.applicantReference}.txt`;
  a.click();
  URL.revokeObjectURL(url);
}

export default function DecisionViewsSection({
  mode,
  loanCase,
  casesList,
  decisionHistory,
  auditLogs,
  prefs,
  onSelectCase,
}: DecisionViewsSectionProps) {
  const navigate = useNavigate();
  const [search, setSearch] = useState("");
  const [docs, setDocs] = useState<CaseDocumentItem[]>(() =>
    loadCaseDocuments(loanCase.applicantReference)
  );

  useEffect(() => {
    setDocs(loadCaseDocuments(loanCase.applicantReference));
  }, [loanCase.applicantReference]);

  function updateDocStatus(id: string, status: DocStatus) {
    setDocs((prev) => {
      const next = prev.map((d) => (d.id === id ? { ...d, status } : d));
      saveCaseDocuments(loanCase.applicantReference, next);
      return next;
    });
  }

  if (mode === "decisions") {
    const q = search.trim().toLowerCase();
    const filtered = casesList.filter(
      (c) =>
        !q ||
        c.applicant_reference.toLowerCase().includes(q) ||
        c.status.toLowerCase().includes(q) ||
        (c.applicant_name || "").toLowerCase().includes(q)
    );

    return (
      <section className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm space-y-5 sm:p-7">
        <div className="flex flex-col gap-3 border-b border-sky-100 pb-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
              <ClipboardCheck className="h-3.5 w-3.5" />
              Decision Management
            </span>
            <h2 className="mt-2 text-xl font-bold text-slate-900">
              Loan Decisions Workbench
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Review 3-step assessment results and open any loan case to record final underwriting sign-off.
            </p>
          </div>
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search case or status..."
              className="w-60 rounded-xl border border-sky-200 bg-slate-50 py-2 pl-8 pr-3 text-xs text-slate-800 focus:border-blue-600 focus:bg-white focus:outline-none"
            />
          </div>
        </div>

        <div className="space-y-3">
          {filtered.length === 0 ? (
            <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-6 text-center text-xs text-slate-600 space-y-2">
              <p>No saved cases found in PostgreSQL. Active draft case: <strong>{loanCase.applicantReference}</strong></p>
              <button
                type="button"
                onClick={() => navigate("/dashboard")}
                className="rounded-xl bg-blue-700 px-4 py-2 font-semibold text-white hover:bg-blue-800"
              >
                Open Active Case Dossier
              </button>
            </div>
          ) : (
            filtered.map((c) => (
              <div
                key={c.case_id}
                className="flex flex-col gap-3 rounded-xl border border-sky-100 bg-sky-50/30 p-4 sm:flex-row sm:items-center sm:justify-between"
              >
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-bold text-slate-900">
                      {c.applicant_reference}
                      {c.applicant_name ? ` · ${c.applicant_name}` : ""}
                    </span>
                    <span className="rounded-full bg-sky-100 px-2.5 py-0.5 text-[11px] font-bold text-blue-800">
                      {c.status}
                    </span>
                  </div>
                  <div className="text-xs text-slate-600">
                    Requested: <strong>{formatCurrencyAmount(c.requested_amount, prefs.currencyFormat)}</strong> ·
                    Credit Risk: <strong>{c.assessments?.CR_01?.summary_label || "Pending"}</strong> ·
                    Inclusion: <strong>{c.assessments?.FI_02?.summary_label || "Pending"}</strong> ·
                    Well-being: <strong>{c.assessments?.FC_04?.summary_label || "Pending"}</strong>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    onSelectCase(c.applicant_reference);
                    navigate("/dashboard");
                  }}
                  className="shrink-0 rounded-xl bg-blue-700 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-800"
                >
                  Open &amp; Decide
                </button>
              </div>
            ))
          )}
        </div>
      </section>
    );
  }

  if (mode === "reports") {
    const verifiedCount = docs.filter((d) => d.status === "Verified").length;
    return (
      <section className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm space-y-6 sm:p-7">
        <div className="flex flex-col gap-3 border-b border-sky-100 pb-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
              <FileText className="h-3.5 w-3.5" />
              Reports &amp; Documents
            </span>
            <h2 className="mt-2 text-xl font-bold text-slate-900">
              Document Verification &amp; Underwriting Reports ({loanCase.applicantReference})
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Track borrower KYC/income documents and export unified underwriting dossiers for committee review.
            </p>
          </div>
          <button
            type="button"
            onClick={() => exportFullUnderwritingDossier(loanCase, docs, prefs)}
            className="inline-flex items-center gap-2 rounded-xl bg-blue-700 px-4 py-2.5 text-xs font-semibold text-white shadow-sm hover:bg-blue-800 shrink-0"
          >
            <Download className="h-4 w-4" />
            Export Full Dossier (.txt)
          </button>
        </div>

        <div className="grid gap-6 lg:grid-cols-12">
          <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-5 lg:col-span-7 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
                <FileCheck2 className="h-4 w-4 text-blue-700" />
                Applicant Document Checklist
              </div>
              <span className="rounded-full bg-white px-2.5 py-0.5 text-[11px] font-bold text-blue-800 border border-sky-200">
                {verifiedCount} / {docs.length} Verified
              </span>
            </div>

            <div className="space-y-2.5">
              {docs.map((doc) => (
                <div
                  key={doc.id}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-sky-100 bg-white p-3.5 text-xs"
                >
                  <span className="font-semibold text-slate-800">{doc.label}</span>
                  <div className="flex items-center gap-1.5">
                    {(["Verified", "Pending", "Missing"] as DocStatus[]).map((st) => (
                      <button
                        key={st}
                        type="button"
                        onClick={() => updateDocStatus(doc.id, st)}
                        className={`rounded-lg px-2.5 py-1 text-[11px] font-bold transition ${
                          doc.status === st
                            ? st === "Verified"
                              ? "bg-emerald-600 text-white"
                              : st === "Pending"
                              ? "bg-amber-500 text-white"
                              : "bg-rose-600 text-white"
                            : "border border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100"
                        }`}
                      >
                        {st}
                      </button>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-5 lg:col-span-5 space-y-3">
            <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
              <CheckCircle2 className="h-4 w-4 text-blue-700" />
              Available Assessment Reports
            </div>
            <div className="space-y-2.5 text-xs">
              <div className="rounded-xl border border-sky-100 bg-white p-4 space-y-2">
                <div className="font-bold text-slate-900">Unified Underwriting Memo</div>
                <p className="text-[11px] text-slate-500">
                  Combines Credit Risk, Financial Inclusion, Well-being, Document Checklist, and Officer Decision.
                </p>
                <button
                  type="button"
                  onClick={() => exportFullUnderwritingDossier(loanCase, docs, prefs)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-blue-700 px-3 py-1.5 font-semibold text-white hover:bg-blue-800"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download Dossier
                </button>
              </div>

              <div className="rounded-xl border border-sky-100 bg-white p-4 space-y-2">
                <div className="font-bold text-slate-900">Financial Well-being PDF / TXT</div>
                <p className="text-[11px] text-slate-500">
                  Detailed SHAP feature contributions, capability gaps, and officer interview questions.
                </p>
                <Link
                  to="/financial-wellbeing"
                  className="inline-flex items-center gap-1.5 rounded-lg border border-sky-200 bg-sky-50 px-3 py-1.5 font-semibold text-blue-800 hover:bg-sky-100"
                >
                  Open Well-being Report
                </Link>
              </div>
            </div>
          </div>
        </div>
      </section>
    );
  }

  // mode === "history"
  return (
    <section className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm space-y-6 sm:p-7">
      <div className="border-b border-sky-100 pb-4">
        <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
          <History className="h-3.5 w-3.5" />
          Audit &amp; History
        </span>
        <h2 className="mt-2 text-xl font-bold text-slate-900">
          Decision History &amp; Case Audit Log ({loanCase.applicantReference})
        </h2>
        <p className="mt-1 text-xs text-slate-500">
          Chronological record of officer lending decisions and system audit events.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-5 space-y-3">
          <h3 className="text-sm font-bold text-slate-900">Recorded Lending Decisions</h3>
          {decisionHistory.length === 0 ? (
            <p className="text-xs text-slate-500">
              No lending decisions recorded yet for {loanCase.applicantReference}.
            </p>
          ) : (
            <div className="space-y-2">
              {decisionHistory.map((d) => (
                <div
                  key={d.decision_id}
                  className="rounded-xl border border-sky-100 bg-white p-3.5 text-xs space-y-1"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-slate-900">{d.decision}</span>
                    <span className="text-[11px] text-slate-500">
                      {formatOfficerDate(d.decided_at, prefs.dateFormat)}
                    </span>
                  </div>
                  {d.notes && <p className="text-slate-600">{d.notes}</p>}
                  <div className="text-[11px] text-slate-400">Officer: {d.officer_id || "System"}</div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-5 space-y-3">
          <h3 className="text-sm font-bold text-slate-900">Case Audit Trail</h3>
          {auditLogs.length === 0 ? (
            <p className="text-xs text-slate-500">
              No audit log entries found for {loanCase.applicantReference}.
            </p>
          ) : (
            <div className="space-y-2">
              {auditLogs.map((log) => (
                <div
                  key={log.log_id}
                  className="rounded-xl border border-sky-100 bg-white p-3.5 text-xs space-y-1"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono font-bold text-blue-800">{log.action}</span>
                    <span className="text-[11px] text-slate-500">
                      {formatOfficerDate(log.created_at, prefs.dateFormat)}
                    </span>
                  </div>
                  <p className="text-slate-600">{log.details}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

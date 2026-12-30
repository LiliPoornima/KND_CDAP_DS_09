import { createContext, ReactNode, useCallback, useContext, useEffect, useState } from "react";
import { apiDelete, apiGet, apiPost } from "../api/client";
import { useAuth } from "./AuthContext";
import type {
  Component02AssessmentApiResponse,
  Component02ResponseValue,
} from "../component02/assessmentSchema";

export interface CreditRiskCaseSummary {
  probability: number;
  threshold: number;
  recommendation: string;
  riskCategory: string;
  requestedCredit: number;
  income: number;
  annuity: number;
  affordabilityConcerns: string[];
  updatedAt: string;
}

export interface FinancialInclusionCaseSummary {
  profileName: string;
  clusterId: number | string;
  dimensionScores: Record<string, number | null>;
  suggestedActionsCount: number;
  updatedAt: string;
}

export interface FinancialWellbeingCaseSummary {
  predictedClass: string;
  confidence: number;
  lowConfidence: boolean;
  gapCount: number;
  strengthCount: number;
  topQuestions: string[];
  updatedAt: string;
}

export interface Component02CaseAssessment {
  sourceResponses: Record<string, Component02ResponseValue>;
  result: Component02AssessmentApiResponse;
  updatedAt: string;
}

export interface OfficerDecisionRecord {
  status: "Pending" | "Approve" | "Approve with Adjusted Terms" | "Decline";
  notes: string;
  updatedAt: string;
}

export interface AuditLogEntry {
  log_id: number;
  officer_id: string | null;
  action: string;
  details: string;
  created_at: string;
}

export interface DecisionHistoryEntry {
  decision_id: number;
  officer_id: string | null;
  decision: string;
  notes: string;
  decided_at: string;
}

export interface LoanCaseListItem {
  case_id: number;
  applicant_reference: string;
  applicant_name: string | null;
  requested_amount: number | null;
  annual_income: number | null;
  status: string;
  assigned_officer_id: string | null;
  updated_at: string;
  assessments: Record<string, any>;
  latest_decision: any;
}

export interface DbStatus {
  connected: boolean;
  error: string | null;
  database_url_masked: string;
  counts: {
    officers: number;
    loan_cases: number;
    assessments: number;
    decisions: number;
  };
}

export interface LoanCaseState {
  applicantReference: string;
  creditRisk: CreditRiskCaseSummary | null;
  financialInclusion: FinancialInclusionCaseSummary | null;
  component02Assessment: Component02CaseAssessment | null;
  financialWellbeing: FinancialWellbeingCaseSummary | null;
  officerDecision: OfficerDecisionRecord | null;
  decisionHistory: DecisionHistoryEntry[];
  auditLogs: AuditLogEntry[];
}

interface LoanCaseContextValue {
  loanCase: LoanCaseState;
  dbStatus: DbStatus | null;
  casesList: LoanCaseListItem[];
  refreshDatabaseState: (refOverride?: string) => Promise<void>;
  setApplicantReference: (ref: string) => Promise<void>;
  createNewCase: (ref: string, applicantName?: string) => Promise<void>;
  selectCase: (ref: string) => Promise<void>;
  recordCreditRisk: (summary: Omit<CreditRiskCaseSummary, "updatedAt">, ref?: string) => Promise<void>;
  recordFinancialInclusion: (summary: Omit<FinancialInclusionCaseSummary, "updatedAt">) => Promise<void>;
  recordComponent02Assessment: (
    sourceResponses: Record<string, Component02ResponseValue>,
    result: Component02AssessmentApiResponse,
    ref?: string,
  ) => Promise<void>;
  recordFinancialWellbeing: (summary: Omit<FinancialWellbeingCaseSummary, "updatedAt">) => Promise<void>;
  saveOfficerDecision: (status: OfficerDecisionRecord["status"], notes: string) => Promise<void>;
  cancelLoanCase: (ref?: string) => Promise<void>;
  resetLoanCase: () => void;
}

const STORAGE_KEY = "finsight_active_loan_case";

const DEFAULT_STATE: LoanCaseState = {
  applicantReference: "APP-2026-0418",
  creditRisk: null,
  financialInclusion: null,
  component02Assessment: null,
  financialWellbeing: null,
  officerDecision: null,
  decisionHistory: [],
  auditLogs: [],
};

const LoanCaseContext = createContext<LoanCaseContextValue | null>(null);

function saveState(next: LoanCaseState) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    // ignore storage errors
  }
}

function hydrateFromBackendCase(c: any): LoanCaseState {
  const assessments = c.assessments || {};
  const cr = assessments.CR_01?.payload || null;
  const fi = assessments.FI_02?.payload || null;
  const fc = assessments.FC_04?.payload || null;
  const c02 = assessments.C02_V1?.payload || null;
  const lastDec = c.latest_decision;

  return {
    applicantReference: c.applicant_reference,
    creditRisk: cr
      ? { ...cr, updatedAt: new Date(assessments.CR_01.created_at).toLocaleTimeString() }
      : null,
    financialInclusion: fi
      ? { ...fi, updatedAt: new Date(assessments.FI_02.created_at).toLocaleTimeString() }
      : null,
    component02Assessment: c02
      ? { ...c02, updatedAt: new Date(assessments.C02_V1.created_at).toLocaleTimeString() }
      : null,
    financialWellbeing: fc
      ? { ...fc, updatedAt: new Date(assessments.FC_04.created_at).toLocaleTimeString() }
      : null,
    officerDecision: lastDec
      ? {
          status: lastDec.decision,
          notes: lastDec.notes,
          updatedAt: new Date(lastDec.decided_at).toLocaleTimeString(),
        }
      : null,
    decisionHistory: c.decision_history || [],
    auditLogs: c.audit_logs || [],
  };
}

export function LoanCaseProvider({ children }: { children: ReactNode }) {
  const { user } = useAuth();
  const [dbStatus, setDbStatus] = useState<DbStatus | null>(null);
  const [casesList, setCasesList] = useState<LoanCaseListItem[]>([]);
  const [loanCase, setLoanCase] = useState<LoanCaseState>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? { ...DEFAULT_STATE, ...(JSON.parse(raw) as Partial<LoanCaseState>) } : DEFAULT_STATE;
    } catch {
      return DEFAULT_STATE;
    }
  });

  function updateLocal(updater: (prev: LoanCaseState) => LoanCaseState) {
    setLoanCase((prev) => {
      const next = updater(prev);
      saveState(next);
      return next;
    });
  }

  const refreshDatabaseState = useCallback(async (refOverride?: string) => {
    try {
      const status = await apiGet<DbStatus>("/api/banking/status");
      setDbStatus(status);
      if (!status.connected) return;

      const listRes = await apiGet<{ cases: LoanCaseListItem[] }>("/api/banking/cases");
      setCasesList(listRes.cases || []);

      const targetRef = refOverride !== undefined ? refOverride : loanCase.applicantReference;
      if (targetRef) {
        try {
          const detail = await apiGet<{ case: any }>(
            `/api/banking/cases/${encodeURIComponent(targetRef)}`
          );
          const hydrated = hydrateFromBackendCase(detail.case);
          setLoanCase(hydrated);
          saveState(hydrated);
        } catch {
          // Case may not exist in DB yet until first save
        }
      }
    } catch {
      // ignore offline DB probe failure
    }
  }, [loanCase.applicantReference]);

  useEffect(() => {
    refreshDatabaseState();
  }, []);

  async function selectCase(ref: string) {
    const cleanRef = ref.trim() || "APP-2026-0418";
    if (dbStatus?.connected) {
      try {
        const detail = await apiGet<{ case: any }>(
          `/api/banking/cases/${encodeURIComponent(cleanRef)}`
        );
        const hydrated = hydrateFromBackendCase(detail.case);
        setLoanCase(hydrated);
        saveState(hydrated);
        return;
      } catch {
        // create if missing
      }
    }
    updateLocal((prev) => ({ ...prev, applicantReference: cleanRef }));
  }

  async function createNewCase(ref: string, applicantName?: string) {
    const cleanRef = ref.trim() || `APP-${Date.now()}`;
    if (dbStatus?.connected) {
      try {
        await apiPost("/api/banking/cases", {
          applicant_reference: cleanRef,
          applicant_name: applicantName || null,
          officer_id: user?.officerId || null,
        });
        await refreshDatabaseState(cleanRef);
        return;
      } catch {
        // fallback to local
      }
    }
    const fresh = { ...DEFAULT_STATE, applicantReference: cleanRef };
    setLoanCase(fresh);
    saveState(fresh);
  }

  async function setApplicantReference(ref: string) {
    await createNewCase(ref);
  }

  async function recordCreditRisk(summary: Omit<CreditRiskCaseSummary, "updatedAt">, ref?: string) {
    const targetRef = (ref && ref.trim()) || loanCase.applicantReference;
    updateLocal((prev) => ({
      ...prev,
      applicantReference: targetRef,
      creditRisk: { ...summary, updatedAt: new Date().toLocaleTimeString() },
    }));

    if (dbStatus?.connected) {
      try {
        await apiPost(`/api/banking/cases/${encodeURIComponent(targetRef)}/assessments`, {
          component_code: "CR_01",
          summary_label: `${summary.recommendation} (${summary.riskCategory})`,
          score_numeric: summary.probability,
          payload_json: summary,
          officer_id: user?.officerId || null,
          requested_amount: summary.requestedCredit,
          annual_income: summary.income,
        });
        await refreshDatabaseState(targetRef);
      } catch {
        // keep local state if DB unreachable
      }
    }
  }

  async function recordFinancialInclusion(summary: Omit<FinancialInclusionCaseSummary, "updatedAt">) {
    const targetRef = loanCase.applicantReference;
    updateLocal((prev) => ({
      ...prev,
      financialInclusion: { ...summary, updatedAt: new Date().toLocaleTimeString() },
    }));

    if (dbStatus?.connected) {
      try {
        await apiPost(`/api/banking/cases/${encodeURIComponent(targetRef)}/assessments`, {
          component_code: "FI_02",
          summary_label: summary.profileName,
          score_numeric: typeof summary.clusterId === "number" ? summary.clusterId : null,
          payload_json: summary,
          officer_id: user?.officerId || null,
        });
        await refreshDatabaseState(targetRef);
      } catch {
        // keep local state
      }
    }
  }

  async function recordComponent02Assessment(
    sourceResponses: Record<string, Component02ResponseValue>,
    result: Component02AssessmentApiResponse,
    ref?: string,
  ) {
    const targetRef = (ref && ref.trim()) || loanCase.applicantReference;
    const assessment = {
      sourceResponses,
      result,
      updatedAt: new Date().toLocaleTimeString(),
    };
    updateLocal((prev) => ({
      ...prev,
      applicantReference: targetRef,
      component02Assessment: assessment,
    }));

    if (dbStatus?.connected) {
      await apiPost(`/api/banking/cases/${encodeURIComponent(targetRef)}/assessments`, {
        component_code: "C02_V1",
        summary_label: result.status,
        score_numeric: null,
        payload_json: {
          sourceResponses,
          result,
        },
        officer_id: user?.officerId || null,
      });
    }
  }

  async function recordFinancialWellbeing(summary: Omit<FinancialWellbeingCaseSummary, "updatedAt">) {
    const targetRef = loanCase.applicantReference;
    updateLocal((prev) => ({
      ...prev,
      financialWellbeing: { ...summary, updatedAt: new Date().toLocaleTimeString() },
    }));

    if (dbStatus?.connected) {
      try {
        await apiPost(`/api/banking/cases/${encodeURIComponent(targetRef)}/assessments`, {
          component_code: "FC_04",
          summary_label: summary.predictedClass,
          score_numeric: summary.confidence,
          payload_json: summary,
          officer_id: user?.officerId || null,
        });
        await refreshDatabaseState(targetRef);
      } catch {
        // keep local state
      }
    }
  }

  async function saveOfficerDecision(status: OfficerDecisionRecord["status"], notes: string) {
    const targetRef = loanCase.applicantReference;
    updateLocal((prev) => ({
      ...prev,
      officerDecision: { status, notes, updatedAt: new Date().toLocaleTimeString() },
    }));

    if (dbStatus?.connected) {
      try {
        await apiPost(`/api/banking/cases/${encodeURIComponent(targetRef)}/decision`, {
          decision: status,
          notes,
          officer_id: user?.officerId || null,
        });
        await refreshDatabaseState(targetRef);
      } catch {
        // keep local state
      }
    }
  }

  async function cancelLoanCase(ref?: string) {
    const targetRef = (ref || loanCase.applicantReference).trim();
    if (dbStatus?.connected && targetRef) {
      try {
        await apiDelete(
          `/api/banking/cases/${encodeURIComponent(targetRef)}`,
          user?.officerId ? { "X-Officer-Id": user.officerId } : undefined
        );
      } catch {
        // Proceed with clearing local state even if case was not yet persisted
      }
    }

    if (!ref || targetRef === loanCase.applicantReference) {
      setLoanCase(DEFAULT_STATE);
      saveState(DEFAULT_STATE);
    }

    if (dbStatus?.connected) {
      await refreshDatabaseState("");
    }
  }

  function resetLoanCase() {
    setLoanCase(DEFAULT_STATE);
    saveState(DEFAULT_STATE);
  }

  return (
    <LoanCaseContext.Provider
      value={{
        loanCase,
        dbStatus,
        casesList,
        refreshDatabaseState,
        setApplicantReference,
        createNewCase,
        selectCase,
        recordCreditRisk,
        recordFinancialInclusion,
        recordComponent02Assessment,
        recordFinancialWellbeing,
        saveOfficerDecision,
        cancelLoanCase,
        resetLoanCase,
      }}
    >
      {children}
    </LoanCaseContext.Provider>
  );
}

export function useLoanCase() {
  const ctx = useContext(LoanCaseContext);
  if (!ctx) throw new Error("useLoanCase must be used inside LoanCaseProvider");
  return ctx;
}

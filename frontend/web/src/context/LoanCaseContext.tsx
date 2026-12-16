import { createContext, ReactNode, useContext, useState } from "react";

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

export interface OfficerDecisionRecord {
  status: "Pending" | "Approve" | "Approve with Adjusted Terms" | "Decline";
  notes: string;
  updatedAt: string;
}

export interface LoanCaseState {
  applicantReference: string;
  creditRisk: CreditRiskCaseSummary | null;
  financialInclusion: FinancialInclusionCaseSummary | null;
  financialWellbeing: FinancialWellbeingCaseSummary | null;
  officerDecision: OfficerDecisionRecord | null;
}

interface LoanCaseContextValue {
  loanCase: LoanCaseState;
  setApplicantReference: (ref: string) => void;
  recordCreditRisk: (summary: Omit<CreditRiskCaseSummary, "updatedAt">, ref?: string) => void;
  recordFinancialInclusion: (summary: Omit<FinancialInclusionCaseSummary, "updatedAt">) => void;
  recordFinancialWellbeing: (summary: Omit<FinancialWellbeingCaseSummary, "updatedAt">) => void;
  saveOfficerDecision: (
    status: OfficerDecisionRecord["status"],
    notes: string
  ) => void;
  resetLoanCase: () => void;
}

const STORAGE_KEY = "finsight_active_loan_case";

const DEFAULT_STATE: LoanCaseState = {
  applicantReference: "APP-2026-0418",
  creditRisk: null,
  financialInclusion: null,
  financialWellbeing: null,
  officerDecision: null,
};

const LoanCaseContext = createContext<LoanCaseContextValue | null>(null);

function saveState(next: LoanCaseState) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    // ignore storage errors
  }
}

export function LoanCaseProvider({ children }: { children: ReactNode }) {
  const [loanCase, setLoanCase] = useState<LoanCaseState>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? { ...DEFAULT_STATE, ...(JSON.parse(raw) as Partial<LoanCaseState>) } : DEFAULT_STATE;
    } catch {
      return DEFAULT_STATE;
    }
  });

  function update(updater: (prev: LoanCaseState) => LoanCaseState) {
    setLoanCase((prev) => {
      const next = updater(prev);
      saveState(next);
      return next;
    });
  }

  function setApplicantReference(ref: string) {
    update((prev) => ({
      ...prev,
      applicantReference: ref.trim() || "APP-2026-0418",
    }));
  }

  function recordCreditRisk(summary: Omit<CreditRiskCaseSummary, "updatedAt">, ref?: string) {
    update((prev) => ({
      ...prev,
      applicantReference: ref && ref.trim() ? ref.trim() : prev.applicantReference,
      creditRisk: { ...summary, updatedAt: new Date().toLocaleTimeString() },
    }));
  }

  function recordFinancialInclusion(summary: Omit<FinancialInclusionCaseSummary, "updatedAt">) {
    update((prev) => ({
      ...prev,
      financialInclusion: { ...summary, updatedAt: new Date().toLocaleTimeString() },
    }));
  }

  function recordFinancialWellbeing(summary: Omit<FinancialWellbeingCaseSummary, "updatedAt">) {
    update((prev) => ({
      ...prev,
      financialWellbeing: { ...summary, updatedAt: new Date().toLocaleTimeString() },
    }));
  }

  function saveOfficerDecision(status: OfficerDecisionRecord["status"], notes: string) {
    update((prev) => ({
      ...prev,
      officerDecision: { status, notes, updatedAt: new Date().toLocaleTimeString() },
    }));
  }

  function resetLoanCase() {
    setLoanCase(DEFAULT_STATE);
    saveState(DEFAULT_STATE);
  }

  return (
    <LoanCaseContext.Provider
      value={{
        loanCase,
        setApplicantReference,
        recordCreditRisk,
        recordFinancialInclusion,
        recordFinancialWellbeing,
        saveOfficerDecision,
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

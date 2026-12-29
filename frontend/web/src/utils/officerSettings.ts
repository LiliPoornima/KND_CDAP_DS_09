export const OFFICER_SETTINGS_KEY = "finsight_officer_settings";
export const CASE_DOCS_STORAGE_KEY = "finsight_case_documents_v1";
export const FOLLOW_UP_TASKS_KEY = "finsight_followup_tasks_v1";

export interface OfficerPreferences {
  highRiskAlerts: boolean;
  pendingCaseReminders: boolean;
  systemAnnouncements: boolean;
  compactQueueRows: boolean;
  requireChecklistConfirmation: boolean;
  currencyFormat: "LKR" | "USD";
  dateFormat: "DD/MM/YYYY" | "YYYY-MM-DD";
  timeZone: string;
  department: string;
  branch: string;
}

export const DEFAULT_OFFICER_PREFS: OfficerPreferences = {
  highRiskAlerts: true,
  pendingCaseReminders: true,
  systemAnnouncements: true,
  compactQueueRows: false,
  requireChecklistConfirmation: true,
  currencyFormat: "LKR",
  dateFormat: "DD/MM/YYYY",
  timeZone: "Asia/Colombo (UTC+05:30)",
  department: "Credit & Loan Operations",
  branch: "Colombo Branch",
};

export function loadOfficerPreferences(): OfficerPreferences {
  try {
    const raw = localStorage.getItem(OFFICER_SETTINGS_KEY);
    if (raw) {
      return { ...DEFAULT_OFFICER_PREFS, ...JSON.parse(raw) };
    }
  } catch {
    // ignore
  }
  return DEFAULT_OFFICER_PREFS;
}

export function formatCurrencyAmount(
  amount: number | null | undefined,
  currency: "LKR" | "USD" = "LKR"
): string {
  if (amount === null || amount === undefined || Number.isNaN(amount)) {
    return "—";
  }
  const prefix = currency === "USD" ? "$" : "LKR ";
  return `${prefix}${amount.toLocaleString()}`;
}

export function formatOfficerDate(
  input: string | Date | null | undefined,
  dateFormat: "DD/MM/YYYY" | "YYYY-MM-DD" = "DD/MM/YYYY"
): string {
  if (!input) return "—";
  const d = input instanceof Date ? input : new Date(input);
  if (Number.isNaN(d.getTime())) return "—";
  const yyyy = d.getFullYear();
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  return dateFormat === "YYYY-MM-DD" ? `${yyyy}-${mm}-${dd}` : `${dd}/${mm}/${yyyy}`;
}

export function getSlaDaysPending(updatedAt: string | null | undefined): {
  days: number;
  label: string;
  tone: "ok" | "warn" | "urgent";
} {
  if (!updatedAt) return { days: 0, label: "New", tone: "ok" };
  const diffMs = Date.now() - new Date(updatedAt).getTime();
  const days = Math.max(0, Math.floor(diffMs / (1000 * 60 * 60 * 24)));
  if (days >= 3) return { days, label: `${days}d · SLA Due`, tone: "urgent" };
  if (days >= 1) return { days, label: `${days}d pending`, tone: "warn" };
  return { days: 0, label: "Today", tone: "ok" };
}

export type DocStatus = "Verified" | "Pending" | "Missing";

export interface CaseDocumentItem {
  id: string;
  label: string;
  status: DocStatus;
}

export const DEFAULT_CASE_DOCUMENTS: CaseDocumentItem[] = [
  { id: "nic", label: "National ID / KYC Verification", status: "Verified" },
  { id: "income", label: "Salary Slips / Income Proof (3 Months)", status: "Pending" },
  { id: "bank", label: "Bank Statements (6 Months)", status: "Pending" },
  { id: "collateral", label: "Utility Bill / Collateral Reference", status: "Missing" },
];

export function loadCaseDocuments(reference: string): CaseDocumentItem[] {
  try {
    const raw = localStorage.getItem(CASE_DOCS_STORAGE_KEY);
    if (raw) {
      const map = JSON.parse(raw) as Record<string, CaseDocumentItem[]>;
      if (map[reference]) return map[reference];
    }
  } catch {
    // ignore
  }
  return DEFAULT_CASE_DOCUMENTS.map((d) => ({ ...d }));
}

export function saveCaseDocuments(reference: string, docs: CaseDocumentItem[]): void {
  try {
    const raw = localStorage.getItem(CASE_DOCS_STORAGE_KEY);
    const map: Record<string, CaseDocumentItem[]> = raw ? JSON.parse(raw) : {};
    map[reference] = docs;
    localStorage.setItem(CASE_DOCS_STORAGE_KEY, JSON.stringify(map));
  } catch {
    // ignore
  }
}

export interface FollowUpTask {
  id: string;
  ref: string;
  task: string;
  due: string;
  priority: "High" | "Normal";
  done: boolean;
}

export const DEFAULT_FOLLOW_UP_TASKS: FollowUpTask[] = [
  {
    id: "TSK-01",
    ref: "APP-2026-0421",
    task: "Verify 3-month bank statements & business registration",
    due: "Today · 4:00 PM",
    priority: "High",
    done: false,
  },
  {
    id: "TSK-02",
    ref: "APP-2026-0425",
    task: "Discuss counterfactual tenure restructuring with applicant",
    due: "Tomorrow · 10:30 AM",
    priority: "High",
    done: false,
  },
  {
    id: "TSK-03",
    ref: "APP-2026-0418",
    task: "Complete Financial Inclusion & Well-being checks",
    due: "In 2 days",
    priority: "Normal",
    done: false,
  },
];

export function loadFollowUpTasks(): FollowUpTask[] {
  try {
    const raw = localStorage.getItem(FOLLOW_UP_TASKS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as FollowUpTask[];
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    }
  } catch {
    // ignore
  }
  return DEFAULT_FOLLOW_UP_TASKS;
}

export function saveFollowUpTasks(tasks: FollowUpTask[]): void {
  try {
    localStorage.setItem(FOLLOW_UP_TASKS_KEY, JSON.stringify(tasks));
    window.dispatchEvent(new Event("finsight-tasks-updated"));
  } catch {
    // ignore
  }
}

const UNDERWRITING_CHECKLIST_KEY = "finsight_underwriting_checklist_v1";

export function loadUnderwritingChecklist(reference: string): number[] {
  try {
    const raw = localStorage.getItem(UNDERWRITING_CHECKLIST_KEY);
    if (raw) {
      const map = JSON.parse(raw) as Record<string, number[]>;
      if (Array.isArray(map[reference])) return map[reference];
    }
  } catch {
    // ignore
  }
  return [];
}

export function saveUnderwritingChecklist(reference: string, checkedIndices: number[]): void {
  try {
    const raw = localStorage.getItem(UNDERWRITING_CHECKLIST_KEY);
    const map: Record<string, number[]> = raw ? JSON.parse(raw) : {};
    map[reference] = checkedIndices;
    localStorage.setItem(UNDERWRITING_CHECKLIST_KEY, JSON.stringify(map));
  } catch {
    // ignore
  }
}

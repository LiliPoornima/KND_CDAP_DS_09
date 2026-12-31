import { createContext, ReactNode, useContext, useEffect, useState } from "react";
import { apiGet, apiPost } from "../api/client";

export type OfficerTitle = "" | "Mr." | "Ms.";

export function stripHonorificTitle(name: string): string {
  return name.trim().replace(/^(mr|ms|mrs|dr)(?:\.\s*|\s+)/i, "").trim();
}

export function formatNameWithTitle(title: string | undefined, name: string): string {
  const cleanName = name.trim();
  if (!cleanName) return "";
  const cleanTitle = (title || "").trim();
  if (!cleanTitle) return cleanName;
  const base = stripHonorificTitle(cleanName);
  return base ? `${cleanTitle} ${base}` : cleanTitle;
}

export function extractHonorificTitle(name: string): OfficerTitle {
  const m = name.trim().match(/^(mr|ms)\.?\s+/i);
  if (!m) return "";
  return m[1].toLowerCase() === "ms" ? "Ms." : "Mr.";
}

export function formatGreetingName(fullName: string | undefined): string {
  const clean = (fullName || "").trim();
  if (!clean) return "";
  const match = clean.match(/^(Mr\.?|Ms\.?|Mrs\.?|Dr\.?)\s+(.+)$/i);
  if (!match) return clean;
  const title = match[1];
  const firstWord = match[2].trim().split(/\s+/)[0];
  return firstWord ? `${title} ${firstWord}` : clean;
}

function resolveSignedInName(
  title: OfficerTitle | undefined,
  customName: string | undefined,
  assignedName: string
): string {
  const preferred = customName?.trim() || assignedName;
  return title ? formatNameWithTitle(title, preferred) : preferred;
}

export interface OfficerUser {
  officerId: string;
  email: string;
  fullName?: string;
  branchCode?: string;
  role: string;
  authMode?: "postgres" | "local";
}

export interface LocalAccountRecord {
  officer_id: string;
  email: string;
  full_name: string;
  branch_code: string;
  role: string;
  password: string;
  is_active: boolean;
  created_at: string;
}

interface AuthContextValue {
  user: OfficerUser | null;
  isAdmin: boolean;
  signIn: (
    officerId: string,
    email: string,
    password: string,
    portal: "officer" | "admin",
    fullName?: string,
    title?: OfficerTitle
  ) => Promise<OfficerUser>;
  signOut: () => void;
}

const STORAGE_KEY = "finsight_officer_session";
export const LOCAL_ACCOUNTS_KEY = "finsight_local_accounts";

const DEFAULT_LOCAL_ACCOUNTS: LocalAccountRecord[] = [
  {
    officer_id: "ADMIN-01",
    email: "admin@finsightbank.com",
    full_name: "System Administrator",
    branch_code: "HQ-000",
    role: "Admin",
    password: "finsight-admin",
    is_active: true,
    created_at: new Date().toISOString(),
  },
  {
    officer_id: "BO-1042",
    email: "officer@finsightbank.com",
    full_name: "Senior Credit Officer",
    branch_code: "HQ-001",
    role: "Credit Decision Officer",
    password: "finsight-officer",
    is_active: true,
    created_at: new Date().toISOString(),
  },
];

export function getLocalAccounts(): LocalAccountRecord[] {
  try {
    const raw = localStorage.getItem(LOCAL_ACCOUNTS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    }
  } catch {
    // ignore
  }
  saveLocalAccounts(DEFAULT_LOCAL_ACCOUNTS);
  return DEFAULT_LOCAL_ACCOUNTS;
}

export function saveLocalAccounts(accounts: LocalAccountRecord[]): void {
  try {
    localStorage.setItem(LOCAL_ACCOUNTS_KEY, JSON.stringify(accounts));
  } catch {
    // ignore
  }
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<OfficerUser | null>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? (JSON.parse(raw) as OfficerUser) : null;
    } catch {
      return null;
    }
  });

  function persist(next: OfficerUser | null) {
    setUser(next);
    try {
      if (next) {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      } else {
        localStorage.removeItem(STORAGE_KEY);
      }
    } catch {
      // ignore storage errors
    }
  }

  useEffect(() => {
    const activeUser = user;
    if (!activeUser?.officerId) return;
    const activeId = activeUser.officerId;
    let cancelled = false;

    async function syncSessionProfile() {
      if (activeUser?.authMode === "local") {
        const match = getLocalAccounts().find((a) => a.officer_id === activeId);
        if (match && match.is_active && match.full_name !== activeUser.fullName) {
          persist({
            ...activeUser,
            email: match.email,
            fullName: match.full_name,
            branchCode: match.branch_code,
            role: match.role,
          });
        }
        return;
      }
      try {
        const res = await apiGet<{ officer: any }>("/api/banking/auth/me", {
          "X-Officer-Id": activeId,
        });
        if (cancelled || !res?.officer) return;
        const nextName = res.officer.full_name;
        if (
          nextName !== activeUser?.fullName ||
          res.officer.email !== activeUser?.email ||
          res.officer.branch_code !== activeUser?.branchCode
        ) {
          persist({
            officerId: res.officer.officer_id,
            email: res.officer.email,
            fullName: nextName,
            branchCode: res.officer.branch_code,
            role: res.officer.role,
            authMode: "postgres",
          });
        }
      } catch {
        // Keep current session when DB/API is temporarily unreachable
      }
    }

    syncSessionProfile();
    return () => {
      cancelled = true;
    };
  }, [user?.officerId, user?.authMode]);

  async function signIn(
    officerId: string,
    email: string,
    password: string,
    portal: "officer" | "admin",
    fullName?: string,
    title?: OfficerTitle
  ): Promise<OfficerUser> {
    const cleanName = fullName?.trim();
    try {
      const res = await apiPost<{ officer: any }>("/api/banking/auth/login", {
        officer_id: officerId,
        email,
        password,
        portal,
      });
      const signedIn: OfficerUser = {
        officerId: res.officer.officer_id,
        email: res.officer.email,
        fullName: resolveSignedInName(title, cleanName, res.officer.full_name),
        branchCode: res.officer.branch_code,
        role: res.officer.role,
        authMode: "postgres",
      };
      persist(signedIn);
      return signedIn;
    } catch (err: any) {
      const msg = String(err?.message || "");
      // When PostgreSQL is offline/unconfigured (503), validate against local role-based accounts
      if (msg.includes("PostgreSQL unavailable") || msg.includes("503")) {
        const accounts = getLocalAccounts();
        const match = accounts.find(
          (a) =>
            a.officer_id.toLowerCase() === officerId.trim().toLowerCase() &&
            a.email.toLowerCase() === email.trim().toLowerCase()
        );
        if (!match || match.password !== password) {
          throw new Error("Invalid ID, email, or password.");
        }
        if (!match.is_active) {
          throw new Error("Account is disabled by administrator.");
        }
        if (portal === "admin" && match.role !== "Admin") {
          throw new Error("Admin privileges required for Admin portal.");
        }
        if (portal === "officer" && match.role === "Admin") {
          throw new Error("This is an Admin account. Please sign in via the Admin Login tab.");
        }

        const signedIn: OfficerUser = {
          officerId: match.officer_id,
          email: match.email,
          fullName: resolveSignedInName(title, cleanName, match.full_name),
          branchCode: match.branch_code,
          role: match.role,
          authMode: "local",
        };
        persist(signedIn);
        return signedIn;
      }
      throw err;
    }
  }

  function signOut() {
    persist(null);
  }

  return (
    <AuthContext.Provider
      value={{
        user,
        isAdmin: user?.role === "Admin",
        signIn,
        signOut,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}

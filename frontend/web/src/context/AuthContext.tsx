import { createContext, ReactNode, useContext, useState } from "react";
import { apiPost } from "../api/client";

export interface OfficerUser {
  officerId: string;
  email: string;
  fullName?: string;
  branchCode?: string;
  role?: string;
  authMode?: "postgres" | "local";
}

interface AuthContextValue {
  user: OfficerUser | null;
  signIn: (officerId: string, email: string, password: string, fullName?: string) => Promise<void>;
  register: (payload: {
    officer_id: string;
    email: string;
    full_name: string;
    branch_code: string;
    password: string;
  }) => Promise<void>;
  signOut: () => void;
}

const STORAGE_KEY = "finsight_officer_session";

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

  async function signIn(officerId: string, email: string, password: string, fullName?: string) {
    const cleanName = fullName?.trim();
    try {
      const res = await apiPost<{ officer: any }>("/api/banking/auth/login", {
        officer_id: officerId,
        email,
        password,
      });
      persist({
        officerId: res.officer.officer_id,
        email: res.officer.email,
        fullName: cleanName || res.officer.full_name,
        branchCode: res.officer.branch_code,
        role: res.officer.role,
        authMode: "postgres",
      });
    } catch (err: any) {
      const msg = String(err?.message || "");
      // If PostgreSQL is offline/unconfigured (503), allow local session fallback
      if (msg.includes("PostgreSQL unavailable") || msg.includes("503")) {
        persist({
          officerId: officerId.trim() || "BO-1042",
          email: email.trim(),
          fullName: cleanName || officerId.trim() || "Bank Officer",
          branchCode: "HQ-001",
          role: "Credit Decision Officer",
          authMode: "local",
        });
        return;
      }
      throw err;
    }
  }

  async function register(payload: {
    officer_id: string;
    email: string;
    full_name: string;
    branch_code: string;
    password: string;
  }) {
    const res = await apiPost<{ officer: any }>("/api/banking/auth/register", payload);
    persist({
      officerId: res.officer.officer_id,
      email: res.officer.email,
      fullName: res.officer.full_name,
      branchCode: res.officer.branch_code,
      role: res.officer.role,
      authMode: "postgres",
    });
  }

  function signOut() {
    persist(null);
  }

  return (
    <AuthContext.Provider value={{ user, signIn, register, signOut }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}

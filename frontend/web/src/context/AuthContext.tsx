import { createContext, ReactNode, useContext, useState } from "react";

interface OfficerUser {
  officerId: string;
  email: string;
}

interface AuthContextValue {
  user: OfficerUser | null;
  signIn: (officerId: string, email: string) => void;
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

  function signIn(officerId: string, email: string) {
    const next = { officerId: officerId.trim() || "BO-1042", email: email.trim() };
    setUser(next);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore storage errors
    }
  }

  function signOut() {
    setUser(null);
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore
    }
  }

  return (
    <AuthContext.Provider value={{ user, signIn, signOut }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}

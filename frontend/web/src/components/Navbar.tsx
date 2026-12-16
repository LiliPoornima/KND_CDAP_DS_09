import { useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { ArrowRight, Landmark, LogIn, Menu, Moon, ShieldCheck, Sun, X } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useTheme } from "../context/ThemeContext";

const NAV_LINKS = [
  { label: "Home", to: "/", hash: "" },
  { label: "Dashboard", to: "/dashboard", hash: "" },
  { label: "How It Works", to: "/", hash: "#how-it-works" },
  { label: "FAQ", to: "/", hash: "#faq" },
  { label: "Contact", to: "/", hash: "#contact" },
];

export default function Navbar() {
  const { pathname, hash } = useLocation();
  const navigate = useNavigate();
  const { user, signIn, register } = useAuth();
  const { isDark, toggleTheme } = useTheme();

  const [mobileOpen, setMobileOpen] = useState(false);
  const [signInOpen, setSignInOpen] = useState(false);
  const [authTab, setAuthTab] = useState<"login" | "register">("login");

  const [officerId, setOfficerId] = useState("BO-1042");
  const [officerEmail, setOfficerEmail] = useState("officer@finsightbank.com");
  const [fullName, setFullName] = useState("Sohan Talukder");
  const [branchCode, setBranchCode] = useState("HQ-001");
  const [password, setPassword] = useState("finsight-officer");
  const [authError, setAuthError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  function handleNavClick(link: (typeof NAV_LINKS)[number]) {
    setMobileOpen(false);
    if (link.to === "/dashboard") {
      navigate("/dashboard");
      return;
    }
    if (!link.hash) {
      navigate("/");
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }
    if (pathname !== "/") {
      navigate(`/${link.hash}`);
      setTimeout(() => {
        const el = document.querySelector(link.hash);
        el?.scrollIntoView({ behavior: "smooth" });
      }, 80);
    } else {
      navigate(`/${link.hash}`);
      const el = document.querySelector(link.hash);
      el?.scrollIntoView({ behavior: "smooth" });
    }
  }

  async function handleAuthSubmit(e: React.FormEvent) {
    e.preventDefault();
    setAuthError(null);
    setSubmitting(true);
    try {
      if (authTab === "login") {
        await signIn(officerId, officerEmail, password, fullName);
      } else {
        await register({
          officer_id: officerId,
          email: officerEmail,
          full_name: fullName || officerId,
          branch_code: branchCode,
          password,
        });
      }
      setSignInOpen(false);
      navigate("/dashboard");
    } catch (err: any) {
      setAuthError(err.message || "Authentication failed.");
    } finally {
      setSubmitting(false);
    }
  }

  function handleGetStarted() {
    setMobileOpen(false);
    if (user) {
      navigate("/dashboard");
    } else {
      setSignInOpen(true);
    }
  }

  return (
    <>
      <header className="navbar-glass sticky top-0 z-50 border-b backdrop-blur-md">
        <div className="flex w-full items-center justify-between px-4 py-3 sm:px-8 lg:px-10">
          {/* Left Corner: Logo & Name */}
          <div className="flex flex-1 items-center justify-start">
            <Link
              to="/"
              onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}
              className="flex items-center gap-2.5 shrink-0 group"
            >
              <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-blue-700 via-blue-600 to-sky-400 text-white shadow-sm shadow-blue-500/25 transition group-hover:scale-105">
                <Landmark className="h-5 w-5" />
              </div>
              <span className="text-lg font-extrabold tracking-tight text-slate-900 dark:text-white whitespace-nowrap">
                FinSight <span className="text-sky-600 dark:text-sky-400">AI</span>
              </span>
            </Link>
          </div>

          {/* Middle: Home, Dashboard, How It Works, FAQ, Contact */}
          <nav className="hidden md:flex items-center justify-center gap-7">
            {NAV_LINKS.map((link) => {
              const isActive =
                link.to === "/dashboard"
                  ? pathname === "/dashboard"
                  : pathname === "/" &&
                    ((!link.hash && !hash) || (link.hash && hash === link.hash));
              return (
                <button
                  key={link.label}
                  type="button"
                  onClick={() => handleNavClick(link)}
                  className={`relative py-1.5 text-sm font-medium whitespace-nowrap transition ${
                    isActive
                      ? "text-blue-700 dark:text-sky-300 font-semibold"
                      : "text-slate-600 dark:text-slate-300 hover:text-blue-700 dark:hover:text-sky-300"
                  }`}
                >
                  {link.label}
                  {isActive && (
                    <span className="absolute bottom-0 left-0 right-0 h-0.5 rounded-full bg-gradient-to-r from-blue-600 to-sky-400" />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Right Corner: Theme Toggle, Sign In & Get Started */}
          <div className="hidden md:flex flex-1 items-center justify-end gap-2.5 shrink-0">
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={isDark ? "Switch to light theme" : "Switch to dark theme"}
              title={isDark ? "Switch to light theme" : "Switch to dark theme"}
              className="flex h-9 w-9 items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-600 transition hover:border-sky-300 hover:bg-sky-50 hover:text-blue-700 dark:border-sky-400/25 dark:bg-navy-900 dark:text-sky-300 dark:hover:bg-navy-800"
            >
              {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
            {user ? (
              <Link
                to="/dashboard"
                className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-sky-50 px-3.5 py-2 text-xs font-semibold text-blue-800 whitespace-nowrap hover:bg-sky-100 dark:border-sky-400/25 dark:bg-navy-800 dark:text-sky-200"
              >
                <ShieldCheck className="h-4 w-4 text-sky-600 dark:text-sky-400" />
                {user.fullName || `Officer ${user.officerId}`}
              </Link>
            ) : (
              <button
                type="button"
                onClick={() => setSignInOpen(true)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-4 py-2 text-sm font-semibold text-slate-700 whitespace-nowrap transition hover:border-sky-300 hover:bg-sky-50 hover:text-blue-700 dark:border-sky-400/25 dark:bg-navy-900 dark:text-slate-200 dark:hover:bg-navy-800"
              >
                <LogIn className="h-4 w-4 text-blue-600 dark:text-sky-400" />
                Sign In
              </button>
            )}
            <button
              type="button"
              onClick={handleGetStarted}
              className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-4 py-2 text-sm font-semibold text-white whitespace-nowrap shadow-md shadow-blue-600/20 transition hover:from-blue-800 hover:to-sky-600"
            >
              {user ? "Open Dashboard" : "Get Started"}
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>

          {/* Mobile Menu Toggle */}
          <button
            type="button"
            onClick={() => setMobileOpen((v) => !v)}
            className="md:hidden rounded-lg p-2 text-slate-600 hover:bg-sky-50"
            aria-label="Toggle menu"
          >
            {mobileOpen ? <X className="h-6 w-6" /> : <Menu className="h-6 w-6" />}
          </button>
        </div>

        {/* Mobile Drawer */}
        {mobileOpen && (
          <div className="md:hidden border-t border-sky-100 bg-white px-4 py-3 space-y-2">
            {NAV_LINKS.map((link) => (
              <button
                key={link.label}
                type="button"
                onClick={() => handleNavClick(link)}
                className="block w-full text-left rounded-lg px-3 py-2 text-sm font-medium text-slate-700 hover:bg-sky-50 hover:text-blue-700"
              >
                {link.label}
              </button>
            ))}
            <div className="flex gap-2 pt-2 border-t border-sky-100">
              {user ? (
                <Link
                  to="/dashboard"
                  onClick={() => setMobileOpen(false)}
                  className="flex-1 text-center rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-3 py-2 text-xs font-semibold text-white"
                >
                  Open Dashboard
                </Link>
              ) : (
                <>
                  <button
                    type="button"
                    onClick={() => {
                      setMobileOpen(false);
                      setSignInOpen(true);
                    }}
                    className="flex-1 rounded-xl border border-sky-200 px-3 py-2 text-xs font-semibold text-blue-700"
                  >
                    Sign In
                  </button>
                  <button
                    type="button"
                    onClick={handleGetStarted}
                    className="flex-1 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-3 py-2 text-xs font-semibold text-white"
                  >
                    Get Started →
                  </button>
                </>
              )}
            </div>
          </div>
        )}
      </header>

      {/* Bank Officer Sign-In / Registration Modal */}
      {signInOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-sm">
          <div className="dark-popover w-full max-w-md rounded-3xl border border-sky-100 bg-white p-6 shadow-2xl">
            <div className="flex items-center justify-between border-b border-sky-100 pb-3">
              <div className="flex items-center gap-2">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-blue-700 to-sky-400 text-white">
                  <Landmark className="h-4 w-4" />
                </div>
                <h3 className="text-base font-bold text-slate-900">Bank Officer Portal</h3>
              </div>
              <button
                type="button"
                onClick={() => setSignInOpen(false)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="mt-3 grid grid-cols-2 gap-1 rounded-xl bg-sky-50 p-1">
              <button
                type="button"
                onClick={() => {
                  setAuthTab("login");
                  setAuthError(null);
                }}
                className={`rounded-lg py-1.5 text-xs font-bold transition ${
                  authTab === "login" ? "bg-white text-blue-700 shadow-sm" : "text-slate-500"
                }`}
              >
                Sign In
              </button>
              <button
                type="button"
                onClick={() => {
                  setAuthTab("register");
                  setAuthError(null);
                }}
                className={`rounded-lg py-1.5 text-xs font-bold transition ${
                  authTab === "register" ? "bg-white text-blue-700 shadow-sm" : "text-slate-500"
                }`}
              >
                Register Officer
              </button>
            </div>

            {authError && (
              <div className="mt-3 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                {authError}
              </div>
            )}

            <form onSubmit={handleAuthSubmit} className="mt-4 space-y-3.5">
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="block text-xs font-semibold text-slate-700 mb-1">
                    Officer ID
                  </label>
                  <input
                    type="text"
                    required
                    value={officerId}
                    onChange={(e) => setOfficerId(e.target.value)}
                    className="w-full rounded-xl border border-sky-200 bg-sky-50/40 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                  />
                </div>
                {authTab === "register" && (
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">
                      Branch Code
                    </label>
                    <input
                      type="text"
                      required
                      value={branchCode}
                      onChange={(e) => setBranchCode(e.target.value)}
                      className="w-full rounded-xl border border-sky-200 bg-sky-50/40 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                    />
                  </div>
                )}
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Officer Full Name
                </label>
                <input
                  type="text"
                  required
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="e.g. Nimali Perera"
                  className="w-full rounded-xl border border-sky-200 bg-sky-50/40 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Bank Email
                </label>
                <input
                  type="email"
                  required
                  value={officerEmail}
                  onChange={(e) => setOfficerEmail(e.target.value)}
                  className="w-full rounded-xl border border-sky-200 bg-sky-50/40 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Password
                </label>
                <input
                  type="password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="w-full rounded-xl border border-sky-200 bg-sky-50/40 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                />
              </div>

              <button
                type="submit"
                disabled={submitting}
                className="w-full rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 py-2.5 text-sm font-bold text-white shadow-md hover:from-blue-800 hover:to-sky-600 disabled:opacity-60"
              >
                {submitting
                  ? "Authenticating..."
                  : authTab === "login"
                  ? "Sign In to Officer Dashboard"
                  : "Create Officer Account"}
              </button>
            </form>
          </div>
        </div>
      )}
    </>
  );
}

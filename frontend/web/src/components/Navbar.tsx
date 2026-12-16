import { useEffect, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { ArrowRight, Landmark, LogIn, Menu, Moon, ShieldCheck, Sun, UserCog, X } from "lucide-react";
import { OfficerTitle, useAuth } from "../context/AuthContext";
import { useTheme } from "../context/ThemeContext";

const NAV_LINKS = [
  { label: "Home", to: "/", hash: "" },
  { label: "Dashboard", to: "/dashboard", hash: "" },
  { label: "How It Works", to: "/", hash: "#how-it-works" },
  { label: "FAQ", to: "/", hash: "#faq" },
  { label: "Contact", to: "/", hash: "#contact" },
];

export default function Navbar() {
  const { pathname, hash, search } = useLocation();
  const navigate = useNavigate();
  const { user, isAdmin, signIn } = useAuth();
  const { isDark, toggleTheme } = useTheme();

  const [mobileOpen, setMobileOpen] = useState(false);
  const [signInOpen, setSignInOpen] = useState(false);
  const [portalTab, setPortalTab] = useState<"officer" | "admin">("officer");
  const [redirectNotice, setRedirectNotice] = useState(false);

  useEffect(() => {
    const params = new URLSearchParams(search);
    if (params.get("signin") === "1" && !user) {
      setRedirectNotice(true);
      setSignInOpen(true);
    }
  }, [search, user]);

  const [officerId, setOfficerId] = useState("BO-1042");
  const [officerEmail, setOfficerEmail] = useState("officer@finsightbank.com");
  const [title, setTitle] = useState<OfficerTitle>("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("finsight-officer");
  const [authError, setAuthError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  function switchPortalTab(next: "officer" | "admin") {
    setPortalTab(next);
    setAuthError(null);
    if (next === "admin") {
      setOfficerId("ADMIN-01");
      setOfficerEmail("admin@finsightbank.com");
      setPassword("finsight-admin");
      setTitle("");
      setFullName("");
    } else {
      setOfficerId("BO-1042");
      setOfficerEmail("officer@finsightbank.com");
      setPassword("finsight-officer");
      setTitle("");
      setFullName("");
    }
  }

  function handleNavClick(link: (typeof NAV_LINKS)[number]) {
    setMobileOpen(false);
    if (link.to === "/dashboard") {
      if (!user) {
        setRedirectNotice(true);
        setSignInOpen(true);
        return;
      }
      navigate(isAdmin ? "/admin/users" : "/dashboard");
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
      const signedIn = await signIn(officerId, officerEmail, password, portalTab, fullName, title);
      setSignInOpen(false);
      setRedirectNotice(false);
      if (signedIn.role === "Admin") {
        navigate("/admin/users");
      } else {
        navigate("/dashboard");
      }
    } catch (err: any) {
      setAuthError(err.message || "Authentication failed.");
    } finally {
      setSubmitting(false);
    }
  }

  function handleGetStarted() {
    setMobileOpen(false);
    if (user) {
      navigate(isAdmin ? "/admin/users" : "/dashboard");
    } else {
      setSignInOpen(true);
    }
  }

  const destinationPath = isAdmin ? "/admin/users" : "/dashboard";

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
                  ? pathname === "/dashboard" || pathname === "/admin/users"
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
                to={destinationPath}
                className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-sky-50 px-3.5 py-2 text-xs font-semibold text-blue-800 whitespace-nowrap hover:bg-sky-100 dark:border-sky-400/25 dark:bg-navy-800 dark:text-sky-200"
              >
                {isAdmin ? (
                  <UserCog className="h-4 w-4 text-sky-600 dark:text-sky-400" />
                ) : (
                  <ShieldCheck className="h-4 w-4 text-sky-600 dark:text-sky-400" />
                )}
                {user.fullName || user.officerId}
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
              {user ? (isAdmin ? "User Management" : "Open Dashboard") : "Get Started"}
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
                  to={destinationPath}
                  onClick={() => setMobileOpen(false)}
                  className="flex-1 text-center rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-3 py-2 text-xs font-semibold text-white"
                >
                  {isAdmin ? "User Management" : "Open Dashboard"}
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

      {/* Bank Officer & Admin Sign-In Modal (No Public Self-Registration) */}
      {signInOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-sm">
          <div className="dark-popover w-full max-w-md rounded-3xl border border-sky-100 bg-white p-6 shadow-2xl">
            <div className="flex items-center justify-between border-b border-sky-100 pb-3 dark:border-sky-400/20">
              <div className="flex items-center gap-2">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-blue-700 to-sky-400 text-white">
                  <Landmark className="h-4 w-4" />
                </div>
                <h3 className="text-base font-bold text-slate-900 dark:text-white">
                  FinSight Banking Sign In
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setSignInOpen(false)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600 dark:hover:bg-navy-800 dark:hover:text-slate-200"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="mt-3 grid grid-cols-2 gap-1 rounded-xl bg-sky-50 p-1 dark:bg-navy-800">
              <button
                type="button"
                onClick={() => switchPortalTab("officer")}
                className={`rounded-lg py-1.5 text-xs font-bold transition ${
                  portalTab === "officer"
                    ? "bg-white text-blue-700 shadow-sm dark:bg-navy-900 dark:text-sky-300"
                    : "text-slate-500 dark:text-slate-400"
                }`}
              >
                Bank Officer Login
              </button>
              <button
                type="button"
                onClick={() => switchPortalTab("admin")}
                className={`rounded-lg py-1.5 text-xs font-bold transition ${
                  portalTab === "admin"
                    ? "bg-white text-blue-700 shadow-sm dark:bg-navy-900 dark:text-sky-300"
                    : "text-slate-500 dark:text-slate-400"
                }`}
              >
                Admin Login
              </button>
            </div>

            <p className="mt-2.5 text-[11px] text-slate-500 dark:text-slate-400">
              {portalTab === "admin"
                ? "Sign in as System Administrator to create and manage Bank Officer accounts."
                : "Bank Officer accounts are provisioned by your System Administrator."}
            </p>

            {redirectNotice && (
              <div className="mt-3 rounded-xl border border-sky-200 bg-sky-50 px-3 py-2 text-xs text-blue-800 dark:border-sky-400/25 dark:bg-sky-950/60 dark:text-sky-200">
                Please sign in to access the dashboard and loan assessment tools.
              </div>
            )}

            {authError && (
              <div className="mt-3 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                {authError}
              </div>
            )}

            <form onSubmit={handleAuthSubmit} className="mt-3.5 space-y-3.5">
              <div>
                <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1">
                  {portalTab === "admin" ? "Admin ID" : "Officer ID"}
                </label>
                <input
                  type="text"
                  required
                  value={officerId}
                  onChange={(e) => setOfficerId(e.target.value)}
                  className="w-full rounded-xl border border-sky-200 bg-sky-50/40 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none dark:border-sky-400/25 dark:bg-navy-800 dark:text-white"
                />
              </div>

              {portalTab === "officer" && (
                <div>
                  <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1">
                    Title &amp; Display Name (optional)
                  </label>
                  <div className="flex gap-2">
                    <select
                      aria-label="Title"
                      value={title}
                      onChange={(e) => setTitle(e.target.value as OfficerTitle)}
                      className="w-24 shrink-0 rounded-xl border border-sky-200 bg-sky-50/40 px-2.5 py-2 text-sm font-semibold text-slate-700 focus:border-blue-500 focus:outline-none dark:border-sky-400/25 dark:bg-navy-800 dark:text-white"
                    >
                      <option value="">Title</option>
                      <option value="Mr.">Mr.</option>
                      <option value="Ms.">Ms.</option>
                    </select>
                    <input
                      type="text"
                      value={fullName}
                      onChange={(e) => setFullName(e.target.value)}
                      placeholder="e.g. John (or leave blank)"
                      className="w-full rounded-xl border border-sky-200 bg-sky-50/40 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none dark:border-sky-400/25 dark:bg-navy-800 dark:text-white"
                    />
                  </div>
                </div>
              )}

              <div>
                <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1">
                  Bank Email
                </label>
                <input
                  type="email"
                  required
                  value={officerEmail}
                  onChange={(e) => setOfficerEmail(e.target.value)}
                  className="w-full rounded-xl border border-sky-200 bg-sky-50/40 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none dark:border-sky-400/25 dark:bg-navy-800 dark:text-white"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1">
                  Password
                </label>
                <input
                  type="password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="w-full rounded-xl border border-sky-200 bg-sky-50/40 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none dark:border-sky-400/25 dark:bg-navy-800 dark:text-white"
                />
              </div>

              <button
                type="submit"
                disabled={submitting}
                className="w-full rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 py-2.5 text-sm font-bold text-white shadow-md hover:from-blue-800 hover:to-sky-600 disabled:opacity-60"
              >
                {submitting
                  ? "Signing in..."
                  : portalTab === "admin"
                  ? "Sign In to User Management"
                  : "Sign In to Officer Dashboard"}
              </button>
            </form>
          </div>
        </div>
      )}
    </>
  );
}

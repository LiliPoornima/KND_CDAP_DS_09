import { ReactNode, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import {
  Bell,
  Briefcase,
  CheckCheck,
  ClipboardCheck,
  Globe,
  Home,
  Landmark,
  LayoutDashboard,
  LogOut,
  Menu,
  ShieldCheck,
  Smartphone,
  User,
  X,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useLoanCase } from "../context/LoanCaseContext";

const SIDEBAR_ITEMS = [
  { to: "/dashboard", label: "Loan Approval Dashboard", icon: LayoutDashboard },
  { to: "/applicant-assessment", label: "Applicant Credit Screening", icon: ClipboardCheck },
  { to: "/credit-risk", label: "Credit Risk & Fairness", icon: ShieldCheck },
  { to: "/financial-inclusion", label: "Financial Inclusion", icon: Smartphone },
  { to: "/financial-wellbeing", label: "Financial Well-being", icon: Briefcase },
  { to: "/market-risk", label: "Market Risk Context", icon: Globe },
];

const INITIAL_NOTIFICATIONS = [
  {
    id: 1,
    title: "Credit Risk Cutoff Active",
    detail: "Home Credit screening threshold is calibrated at 10.0%.",
    time: "Just now",
    unread: true,
  },
  {
    id: 2,
    title: "Well-being Model Ready",
    detail: "CFPB NFWBS capability classifier & SHAP explainer loaded.",
    time: "5m ago",
    unread: true,
  },
  {
    id: 3,
    title: "Underwriting Reminder",
    detail: "Export PDF/CSV audit summaries for every reviewed loan file.",
    time: "Today",
    unread: false,
  },
];

export default function DashboardLayout({ children }: { children: ReactNode }) {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const { user, signOut } = useAuth();
  const { loanCase } = useLoanCase();
  const completedChecks = [
    loanCase.creditRisk,
    loanCase.financialInclusion,
    loanCase.financialWellbeing,
  ].filter(Boolean).length;
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [notifications, setNotifications] = useState(INITIAL_NOTIFICATIONS);

  const unreadCount = notifications.filter((n) => n.unread).length;
  const officerLabel = user?.officerId || "BO-1042";
  const officerEmail = user?.email || "officer@finsightbank.com";
  const initials = officerLabel.slice(0, 2).toUpperCase();

  function handleSignOut() {
    setProfileOpen(false);
    signOut();
    navigate("/");
  }

  function markAllRead() {
    setNotifications((prev) => prev.map((n) => ({ ...n, unread: false })));
  }

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between bg-gradient-to-b from-navy-950 via-navy-900 to-blue-900 text-white p-4">
      <div className="space-y-6">
        {/* Brand */}
        <Link to="/" className="flex items-center gap-2.5 px-2 pt-1">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-sky-400 to-blue-500 text-slate-950 shadow-md">
            <Landmark className="h-5 w-5" />
          </div>
          <div>
            <div className="text-base font-extrabold tracking-tight text-white">
              FinSight <span className="text-sky-300">AI</span>
            </div>
            <div className="text-[11px] text-sky-200/80">Officer Workspace</div>
          </div>
        </Link>

        {/* Officer Pill */}
        <div className="rounded-2xl border border-sky-300/20 bg-white/10 p-3 backdrop-blur-sm">
          <div className="text-[10px] font-bold uppercase tracking-wider text-sky-300">
            Signed In Officer
          </div>
          <div className="mt-1 text-sm font-bold text-white">{officerLabel}</div>
          <div className="truncate text-xs text-sky-200/80">{officerEmail}</div>
        </div>

        {/* Navigation Links */}
        <nav className="space-y-1.5">
          <div className="px-2 pb-1 text-[10px] font-bold uppercase tracking-widest text-sky-300/80">
            Loan Decision Modules
          </div>
          {SIDEBAR_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = pathname === item.to;
            return (
              <Link
                key={item.to}
                to={item.to}
                onClick={() => setSidebarOpen(false)}
                className={`flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition ${
                  active
                    ? "bg-gradient-to-r from-sky-400 to-blue-500 text-slate-950 font-bold shadow-md shadow-sky-500/20"
                    : "text-sky-100/90 hover:bg-white/10 hover:text-white"
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? "text-slate-950" : "text-sky-300"}`} />
                <span className="truncate">{item.label}</span>
              </Link>
            );
          })}
        </nav>
      </div>

      {/* Bottom Actions */}
      <div className="space-y-3 pt-6 border-t border-sky-300/15">
        <div className="rounded-xl border border-sky-300/20 bg-sky-950/50 p-3 text-[11px] leading-relaxed text-sky-200/90">
          Human-led lending support. Final credit decisions remain with the bank officer and
          institutional policy.
        </div>
        <div className="flex flex-col gap-1.5">
          <Link
            to="/"
            className="flex items-center gap-2 rounded-xl px-3 py-2 text-xs font-semibold text-sky-100 hover:bg-white/10"
          >
            <Home className="h-4 w-4 text-sky-300" />
            Back to Public Home
          </Link>
          {user && (
            <button
              type="button"
              onClick={handleSignOut}
              className="flex items-center gap-2 rounded-xl px-3 py-2 text-xs font-semibold text-rose-200 hover:bg-rose-500/20 text-left"
            >
              <LogOut className="h-4 w-4" />
              Sign Out
            </button>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-gradient-to-br from-sky-50 via-slate-50 to-blue-50">
      {/* Desktop Left Sidebar */}
      <aside className="hidden lg:block w-72 shrink-0 sticky top-0 h-screen shadow-xl z-30">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {sidebarOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-950/50 backdrop-blur-sm"
            onClick={() => setSidebarOpen(false)}
          />
          <aside className="relative w-72 max-w-[85vw] h-full shadow-2xl z-10">
            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              className="absolute top-3 right-3 rounded-lg p-1.5 text-sky-200 hover:bg-white/10"
              aria-label="Close sidebar"
            >
              <X className="h-5 w-5" />
            </button>
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex flex-1 flex-col min-w-0">
        {/* Top Bar with Notification Bell & User Profile in Top-Right Corner */}
        <header className="sticky top-0 z-20 flex items-center justify-between border-b border-sky-100 bg-white/95 px-4 py-3 backdrop-blur-md lg:px-8">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="rounded-lg border border-sky-200 p-2 text-blue-700 hover:bg-sky-50 lg:hidden"
              aria-label="Open sidebar"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <span className="text-xs font-bold uppercase tracking-wider text-sky-600">
                Bank Officer Portal
              </span>
              <div className="text-sm font-bold text-slate-900">
                {SIDEBAR_ITEMS.find((i) => i.to === pathname)?.label || "Officer Workspace"}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <Link
              to="/dashboard"
              className="hidden md:inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 transition hover:border-sky-300 hover:bg-sky-50"
            >
              <span className="h-2 w-2 rounded-full bg-sky-500" />
              Case: <span className="text-blue-700 font-bold">{loanCase.applicantReference}</span>
              <span className="rounded-md bg-sky-100 px-1.5 py-0.5 text-[10px] font-bold text-blue-800">
                {completedChecks}/3
              </span>
            </Link>
            <Link
              to="/applicant-assessment"
              className="hidden sm:inline-flex items-center rounded-xl border border-sky-200 bg-sky-50/70 px-3.5 py-2 text-xs font-semibold text-blue-800 transition hover:bg-sky-100"
            >
              + New Loan Screening
            </Link>

            {/* Notification Bell */}
            <div className="relative">
              <button
                type="button"
                onClick={() => {
                  setNotifOpen((v) => !v);
                  setProfileOpen(false);
                }}
                className="relative flex h-10 w-10 items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-600 shadow-sm transition hover:border-sky-300 hover:bg-sky-50 hover:text-blue-700"
                aria-label="Notifications"
              >
                <Bell className="h-4 w-4" />
                {unreadCount > 0 && (
                  <span className="absolute top-2 right-2 flex h-2 w-2 rounded-full bg-blue-600 ring-2 ring-white" />
                )}
              </button>

              {notifOpen && (
                <div className="absolute right-0 mt-2 w-80 rounded-2xl border border-sky-100 bg-white p-3 shadow-xl z-40">
                  <div className="flex items-center justify-between border-b border-sky-100 pb-2 px-1">
                    <span className="text-xs font-bold text-slate-900">
                      Notifications ({unreadCount} unread)
                    </span>
                    <button
                      type="button"
                      onClick={markAllRead}
                      className="inline-flex items-center gap-1 text-[11px] font-semibold text-blue-600 hover:underline"
                    >
                      <CheckCheck className="h-3.5 w-3.5" />
                      Mark read
                    </button>
                  </div>
                  <div className="mt-2 space-y-2 max-h-64 overflow-y-auto">
                    {notifications.map((n) => (
                      <div
                        key={n.id}
                        className={`rounded-xl p-2.5 text-xs ${
                          n.unread ? "bg-sky-50 border border-sky-100" : "bg-slate-50/70"
                        }`}
                      >
                        <div className="flex items-center justify-between font-bold text-slate-900">
                          <span>{n.title}</span>
                          <span className="text-[10px] font-normal text-slate-400">{n.time}</span>
                        </div>
                        <p className="mt-0.5 text-[11px] text-slate-600">{n.detail}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* User Profile Avatar & Dropdown */}
            <div className="relative">
              <button
                type="button"
                onClick={() => {
                  setProfileOpen((v) => !v);
                  setNotifOpen(false);
                }}
                className="flex items-center gap-2 rounded-full border border-sky-200 bg-white p-1 pr-3 shadow-sm transition hover:border-sky-300 hover:bg-sky-50/70"
                aria-label="User profile"
              >
                <div className="relative flex h-8 w-8 items-center justify-center rounded-full bg-gradient-to-br from-blue-700 via-blue-600 to-sky-400 text-xs font-extrabold text-white shadow-inner">
                  {initials}
                  <span className="absolute -bottom-0.5 -right-0.5 h-2.5 w-2.5 rounded-full bg-emerald-400 ring-2 ring-white" />
                </div>
                <span className="hidden md:inline text-xs font-semibold text-slate-700">
                  {officerLabel}
                </span>
              </button>

              {profileOpen && (
                <div className="absolute right-0 mt-2 w-64 rounded-2xl border border-sky-100 bg-white p-3 shadow-xl z-40">
                  <div className="flex items-center gap-3 border-b border-sky-100 pb-3 px-1">
                    <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-blue-700 to-sky-400 text-sm font-extrabold text-white">
                      {initials}
                    </div>
                    <div className="min-w-0">
                      <div className="truncate text-sm font-bold text-slate-900">
                        Officer {officerLabel}
                      </div>
                      <div className="truncate text-xs text-slate-500">{officerEmail}</div>
                      <div className="text-[10px] font-semibold text-blue-600">
                        Credit Decision Officer
                      </div>
                    </div>
                  </div>
                  <div className="mt-2 space-y-1">
                    <Link
                      to="/dashboard"
                      onClick={() => setProfileOpen(false)}
                      className="flex items-center gap-2 rounded-xl px-2.5 py-2 text-xs font-medium text-slate-700 hover:bg-sky-50 hover:text-blue-700"
                    >
                      <User className="h-3.5 w-3.5 text-sky-600" />
                      Officer Dashboard
                    </Link>
                    <Link
                      to="/"
                      onClick={() => setProfileOpen(false)}
                      className="flex items-center gap-2 rounded-xl px-2.5 py-2 text-xs font-medium text-slate-700 hover:bg-sky-50 hover:text-blue-700"
                    >
                      <Home className="h-3.5 w-3.5 text-sky-600" />
                      Public Homepage
                    </Link>
                    <button
                      type="button"
                      onClick={handleSignOut}
                      className="flex w-full items-center gap-2 rounded-xl px-2.5 py-2 text-xs font-semibold text-rose-600 hover:bg-rose-50 text-left"
                    >
                      <LogOut className="h-3.5 w-3.5" />
                      Sign Out
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        </header>

        <main className="flex-1">{children}</main>
      </div>
    </div>
  );
}

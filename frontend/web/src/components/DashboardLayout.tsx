import { ReactNode, useCallback, useEffect, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import {
  Bell,
  Activity,
  Briefcase,
  Calculator,
  CheckCheck,
  ClipboardCheck,
  FileText,
  Folder,
  History,
  Home,
  Landmark,
  Layers,
  LayoutDashboard,
  LogOut,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Settings,
  ShieldCheck,
  Smartphone,
  Sun,
  User,
  UserCog,
  Users,
  Wallet,
  X,
} from "lucide-react";
import { apiGet } from "../api/client";
import { stripHonorificTitle, useAuth } from "../context/AuthContext";
import { useLoanCase } from "../context/LoanCaseContext";
import { useTheme } from "../context/ThemeContext";
import {
  getLocalNotifications,
  getReadNotificationIds,
  NotificationRecord,
  saveReadNotificationIds,
} from "../context/notificationsStore";
import { loadFollowUpTasks, loadOfficerPreferences } from "../utils/officerSettings";
import UpcomingTaskToast from "./UpcomingTaskToast";

const SIDEBAR_SECTIONS = [
  {
    title: "WORKSPACE",
    items: [
      { to: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
      { to: "/applicant-assessment", label: "Applicant Credit Screening", icon: ClipboardCheck },
      { to: "/dashboard?section=profiles", label: "Applicant Profiles", icon: Users },
    ],
  },
  {
    title: "ASSESSMENT",
    items: [
      { to: "/__component02__", label: "Component 02 · Inclusion", icon: Activity },
      { to: "/credit-risk", label: "Credit Risk Assessment", icon: ShieldCheck },
      { to: "/financial-inclusion", label: "Financial Inclusion", icon: Smartphone },
      { to: "/financial-wellbeing", label: "Financial Well-being", icon: Wallet },
      { to: "/dashboard?section=calculator", label: "Loan Calculator", icon: Calculator },
      { to: "/market-risk", label: "Market Risk Context", icon: Globe },
    ],
  },
  {
    title: "DECISION MANAGEMENT",
    items: [
      { to: "/integrated-assessment", label: "Integrated Report", icon: Layers },
      { to: "/dashboard?section=decisions", label: "Loan Decisions", icon: ClipboardCheck },
      { to: "/dashboard?section=reports", label: "Reports & Documents", icon: FileText },
      { to: "/dashboard?section=history", label: "Decision History", icon: History },
    ],
  },
];
];

const SIDEBAR_ITEMS = SIDEBAR_SECTIONS.flatMap((s) => s.items);

export default function DashboardLayout({ children }: { children: ReactNode }) {
  const { pathname, search } = useLocation();
  const currentPath = `${pathname}${search}`;
  const navigate = useNavigate();
  const { user, isAdmin, signOut } = useAuth();
  const { loanCase, dbStatus, selectCase } = useLoanCase();
  const component02Path = `/assessments/${encodeURIComponent(loanCase.applicantReference)}/component-02/overview`; 
  const { isDark, toggleTheme } = useTheme();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [pinned, setPinned] = useState<boolean>(() => {
    try {
      return localStorage.getItem("finsight_sidebar_pinned") === "true";
    } catch {
      return false;
    }
  });
  const [sidebarHovered, setSidebarHovered] = useState(false);
  const isDesktopCollapsed = !pinned && !sidebarHovered;
  const [notifOpen, setNotifOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [notifications, setNotifications] = useState<NotificationRecord[]>([]);
  const [readIds, setReadIds] = useState<number[]>(getReadNotificationIds);

  const buildTaskAlerts = useCallback((): NotificationRecord[] => {
    const prefs = loadOfficerPreferences();
    if (!prefs.pendingCaseReminders) return [];
    return loadFollowUpTasks()
      .filter((t) => !t.done)
      .map((t, idx) => ({
        notification_id: -(1000 + idx),
        title: `Upcoming Task · ${t.ref}`,
        detail: `${t.task} (${t.due})`,
        target_officer_id: null,
        priority: t.priority === "High" ? "important" : "info",
        is_active: true,
        created_by: "Task Reminder",
        created_at: new Date().toISOString(),
      }));
  }, []);

  const fetchNotifications = useCallback(async () => {
    const taskAlerts = buildTaskAlerts();
    if (dbStatus?.connected && user?.authMode === "postgres") {
      try {
        const res = await apiGet<{ notifications: NotificationRecord[] }>(
          `/api/banking/notifications?officer_id=${encodeURIComponent(user.officerId)}`
        );
        setNotifications([...taskAlerts, ...(res.notifications || [])]);
        return;
      } catch {
        // fallback below
      }
    }
    const local = getLocalNotifications().filter(
      (n) =>
        n.is_active &&
        (!n.target_officer_id || n.target_officer_id === user?.officerId)
    );
    setNotifications([...taskAlerts, ...local]);
  }, [buildTaskAlerts, dbStatus?.connected, user?.authMode, user?.officerId]);

  useEffect(() => {
    fetchNotifications();
    const onTasksUpdated = () => fetchNotifications();
    window.addEventListener("finsight-tasks-updated", onTasksUpdated);
    return () => window.removeEventListener("finsight-tasks-updated", onTasksUpdated);
  }, [fetchNotifications, pathname]);

  function toggleCollapsed() {
    setPinned((prev) => {
      const next = !prev;
      try {
        localStorage.setItem("finsight_sidebar_pinned", String(next));
      } catch {
        // ignore
      }
      return next;
    });
  }

  const unreadCount = notifications.filter((n) => !readIds.includes(n.notification_id)).length;
  const officerLabel = user?.officerId || "BO-1042";
  const officerName = user?.fullName || `Officer ${officerLabel}`;
  const officerEmail = user?.email || "officer@finsightbank.com";
  const bareName = stripHonorificTitle(officerName) || officerName;
  const nameParts = bareName.trim().split(/\s+/);
  const initials =
    nameParts.length >= 2
      ? (nameParts[0][0] + nameParts[1][0]).toUpperCase()
      : bareName.slice(0, 2).toUpperCase();

  function handleSignOut() {
    setProfileOpen(false);
    signOut();
    navigate("/");
  }

  function markAllRead() {
    const allIds = notifications.map((n) => n.notification_id);
    const merged = Array.from(new Set([...readIds, ...allIds]));
    setReadIds(merged);
    saveReadNotificationIds(merged);
  }

  async function handleNotificationClick(n: NotificationRecord) {
    if (!readIds.includes(n.notification_id)) {
      const nextRead = Array.from(new Set([...readIds, n.notification_id]));
      setReadIds(nextRead);
      saveReadNotificationIds(nextRead);
    }
    setNotifOpen(false);

    const combined = `${n.title} ${n.detail}`;
    const caseMatch = combined.match(/(APP-\d{4}-\d+)/i);
    if (caseMatch) {
      await selectCase(caseMatch[1].toUpperCase());
      navigate("/dashboard");
      return;
    }
    if (/audit|export|report|pdf/i.test(combined)) {
      navigate("/dashboard?section=reports");
      return;
    }
    if (/credit risk|cutoff|screening/i.test(combined)) {
      navigate("/applicant-assessment");
    }
  }

  const renderSidebar = (isCollapsed: boolean) => (
    <div
      className={`flex h-full flex-col justify-between bg-[#0B1D39] text-white ${
        isCollapsed ? "p-3 items-center" : "px-4 py-5"
      }`}
    >
      <div className={`sidebar-scroll space-y-5 overflow-y-auto ${isCollapsed ? "w-full flex flex-col items-center" : "pr-1"}`}>
        {/* Brand + Pin Toggle */}
        <div
          className={`flex items-center ${
            isCollapsed ? "flex-col gap-3" : "justify-between px-2"
          }`}
        >
          <Link to="/dashboard" className="flex items-center gap-2.5" title="FinSight AI">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-sky-400 to-blue-500 text-slate-950 shadow-md">
              <Landmark className="h-5 w-5" />
            </div>
            {!isCollapsed && (
              <div>
                <div className="text-base font-extrabold tracking-tight text-white">
                  FinSight <span className="text-sky-300">AI</span>
                </div>
                <div className="text-[11px] text-sky-300/75">Loan Decision Support</div>
              </div>
            )}
          </Link>

          <button
            type="button"
            onClick={toggleCollapsed}
            title={pinned ? "Unpin sidebar (auto-minimize)" : "Pin sidebar open"}
            aria-label={pinned ? "Unpin sidebar" : "Pin sidebar"}
            className="hidden lg:flex h-8 w-8 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-sky-300 transition hover:bg-white/10 hover:text-white"
          >
            {pinned ? (
              <PanelLeftClose className="h-4 w-4" />
            ) : (
              <PanelLeftOpen className="h-4 w-4" />
            )}
          </button>
        </div>

        {/* Navigation Sections */}
        <nav className={`space-y-5 ${isCollapsed ? "w-full flex flex-col items-center" : ""}`}>
          {SIDEBAR_SECTIONS.map((section) => (
            <div
              key={section.title}
              className={`space-y-1 ${isCollapsed ? "w-full flex flex-col items-center" : ""}`}
            >
              {!isCollapsed && (
                <div className="px-2 pb-1 text-[11px] font-semibold uppercase tracking-wider text-sky-300/80">
                  {section.title}
                </div>
              )}
              {section.items.map((item) => {
                const Icon = item.icon;
                const active = currentPath === item.to;
                return (
                  <Link
                    key={item.to}
                    to={item.to}
                    title={item.label}
                    onClick={() => setSidebarOpen(false)}
                    className={`flex items-center transition ${
                      isCollapsed
                        ? "h-10 w-10 justify-center rounded-xl"
                        : "gap-3 rounded-xl px-2.5 py-2.5 text-sm font-semibold"
                    } ${
                      active
                        ? "bg-white/15 text-white shadow-sm"
                        : "text-slate-100/90 hover:bg-white/10 hover:text-white"
                    }`}
                  >
                    <Icon className={`h-4 w-4 shrink-0 ${active ? "text-sky-300" : "text-sky-300/85"}`} />
                    {!isCollapsed && <span className="truncate">{item.label}</span>}
                  </Link>
                );
              })}
            </div>
          ))}

          {isAdmin && (
            <div className={`space-y-1 ${isCollapsed ? "w-full flex flex-col items-center" : ""}`}>
              {!isCollapsed && (
                <div className="px-2 pb-1 text-[11px] font-semibold uppercase tracking-wider text-sky-300/80">
                  ADMINISTRATION
                </div>
              )}
              <Link
                to="/admin/users"
                title="User Management"
                onClick={() => setSidebarOpen(false)}
                className={`flex items-center transition ${
                  isCollapsed
                    ? "h-10 w-10 justify-center rounded-xl"
                    : "gap-3 rounded-xl px-2.5 py-2.5 text-sm font-semibold"
                } ${
                  pathname === "/admin/users"
                    ? "bg-white/15 text-white shadow-sm"
                    : "text-slate-100/90 hover:bg-white/10 hover:text-white"
                }`}
              >
                <UserCog className="h-4 w-4 shrink-0 text-sky-300/85" />
                {!isCollapsed && <span className="truncate">User Management</span>}
              </Link>
              <Link
                to="/admin/notifications"
                title="Notifications"
                onClick={() => setSidebarOpen(false)}
                className={`flex items-center transition ${
                  isCollapsed
                    ? "h-10 w-10 justify-center rounded-xl"
                    : "gap-3 rounded-xl px-2.5 py-2.5 text-sm font-semibold"
                } ${
                  pathname === "/admin/notifications"
                    ? "bg-white/15 text-white shadow-sm"
                    : "text-slate-100/90 hover:bg-white/10 hover:text-white"
                }`}
              >
                <Bell className="h-4 w-4 shrink-0 text-sky-300/85" />
                {!isCollapsed && <span className="truncate">Notifications</span>}
              </Link>
            </div>
          )}
          {SIDEBAR_ITEMS.map((item) => {
            const Icon = item.icon;
            const href = item.to === "/__component02__" ? component02Path : item.to;
            const active = item.to === "/__component02__"
              ? pathname.startsWith("/assessments/") && pathname.includes("/component-02/")
              : pathname === item.to;
            return (
              <Link
                key={item.to}
                to={href}
                title={item.label}
                onClick={() => setSidebarOpen(false)}
                className={`flex items-center transition ${
                  isCollapsed
                    ? "h-11 w-11 justify-center rounded-xl"
                    : "gap-3 rounded-xl px-3 py-2.5 text-sm font-medium"
                } ${
                  active
                    ? "bg-gradient-to-r from-sky-400 to-blue-500 text-slate-950 font-bold shadow-md shadow-sky-500/20"
                    : "text-sky-100/90 hover:bg-white/10 hover:text-white"
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? "text-slate-950" : "text-sky-300"}`} />
                {!isCollapsed && <span className="truncate">{item.label}</span>}
              </Link>
            );
          })}
        </nav>
      </div>

      {/* Bottom Settings */}
      <div
        className={`pt-3 border-t border-white/10 ${
          isCollapsed ? "w-full flex flex-col items-center" : ""
        }`}
      >
        <Link
          to="/dashboard?section=settings"
          title="Settings"
          onClick={() => setSidebarOpen(false)}
          className={`flex items-center transition ${
            isCollapsed
              ? "h-10 w-10 justify-center rounded-xl"
              : "gap-3 rounded-xl px-2.5 py-2.5 text-sm font-medium"
          } ${
            currentPath === "/dashboard?section=settings"
              ? "bg-white/15 text-white"
              : "text-slate-200/90 hover:bg-white/10 hover:text-white"
          }`}
        >
          <Settings className="h-4 w-4 shrink-0 text-sky-300/85" />
          {!isCollapsed && <span>Settings</span>}
        </Link>
      </div>
    </div>
  );

  return (
    <div className="dashboard-shell flex min-h-screen bg-gradient-to-br from-sky-50 via-slate-50 to-blue-50">
      {/* Desktop Left Sidebar (Hover-expandable, optionally pinned) */}
      <aside
        onMouseEnter={() => setSidebarHovered(true)}
        onMouseLeave={() => setSidebarHovered(false)}
        className={`hidden lg:block shrink-0 sticky top-0 h-screen shadow-xl z-30 transition-all duration-300 ${
          isDesktopCollapsed ? "w-20" : "w-72"
        }`}
      >
        {renderSidebar(isDesktopCollapsed)}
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
            {renderSidebar(false)}
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex flex-1 flex-col min-w-0">
        {/* Top Bar with Theme Toggle, Notification Bell & User Profile in Top-Right Corner */}
        <header className="navbar-glass sticky top-0 z-20 flex items-center justify-between border-b px-4 py-3 backdrop-blur-md lg:px-8">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="rounded-lg border border-sky-200 p-2 text-blue-700 hover:bg-sky-50 lg:hidden dark:border-sky-400/25 dark:text-sky-300"
              aria-label="Open sidebar"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <span className="text-xs font-bold uppercase tracking-wider text-sky-600 dark:text-sky-400">
                Bank Officer Portal
              </span>
              <div className="text-sm font-bold text-slate-900 dark:text-white">
                {pathname.startsWith("/assessments/") && pathname.includes("/component-02/")
                  ? "Component 02 · Financial Inclusion"
                  : pathname === "/admin/users"
                  ? "User Management"
                  : pathname === "/admin/notifications"
                  ? "Notification Management"
                  : SIDEBAR_ITEMS.find((i) => i.to === currentPath)?.label ||
                    SIDEBAR_ITEMS.find((i) => i.to === pathname)?.label ||
                    "Officer Workspace"}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <Link
              to="/applicant-assessment?flow=assessment"
              className="hidden sm:inline-flex items-center rounded-xl border border-sky-200 bg-sky-50/70 px-3.5 py-2 text-xs font-semibold text-blue-800 transition hover:bg-sky-100 dark:border-sky-400/25 dark:bg-navy-800 dark:text-sky-200 dark:hover:bg-navy-700"
            >
              + New Loan Screening
            </Link>

            {/* Light / Dark Theme Toggle */}
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={isDark ? "Switch to light theme" : "Switch to dark theme"}
              title={isDark ? "Switch to light theme" : "Switch to dark theme"}
              className="flex h-10 w-10 items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-600 shadow-sm transition hover:border-sky-300 hover:bg-sky-50 hover:text-blue-700 dark:border-sky-400/25 dark:bg-navy-900 dark:text-sky-300 dark:hover:bg-navy-800"
            >
              {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>

            {/* Notification Bell */}
            <div className="relative">
              <button
                type="button"
                onClick={() => {
                  setNotifOpen((v) => !v);
                  setProfileOpen(false);
                }}
                className="relative flex h-10 w-10 items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-600 shadow-sm transition hover:border-sky-300 hover:bg-sky-50 hover:text-blue-700 dark:border-sky-400/25 dark:bg-navy-900 dark:text-sky-300 dark:hover:bg-navy-800"
                aria-label="Notifications"
              >
                <Bell className="h-4 w-4" />
                {unreadCount > 0 && (
                  <span className="absolute top-2 right-2 flex h-2 w-2 rounded-full bg-blue-600 ring-2 ring-white dark:ring-navy-900" />
                )}
              </button>

              {notifOpen && (
                <div className="dark-popover absolute right-0 mt-2 w-80 rounded-2xl border border-sky-100 bg-white p-3 shadow-xl z-40">
                  <div className="flex items-center justify-between border-b border-sky-100 dark:border-sky-400/15 pb-2 px-1">
                    <span className="text-xs font-bold text-slate-900 dark:text-white">
                      Notifications ({unreadCount} unread)
                    </span>
                    <div className="flex items-center gap-2">
                      {isAdmin && (
                        <Link
                          to="/admin/notifications"
                          onClick={() => setNotifOpen(false)}
                          className="text-[11px] font-semibold text-blue-600 dark:text-sky-400 hover:underline"
                        >
                          Manage
                        </Link>
                      )}
                      <button
                        type="button"
                        onClick={markAllRead}
                        className="inline-flex items-center gap-1 text-[11px] font-semibold text-blue-600 dark:text-sky-400 hover:underline"
                      >
                        <CheckCheck className="h-3.5 w-3.5" />
                        Mark read
                      </button>
                    </div>
                  </div>
                  <div className="sidebar-scroll mt-2 space-y-2 max-h-64 overflow-y-auto pr-1">
                    {notifications.length === 0 ? (
                      <div className="p-3 text-center text-xs text-slate-400">
                        No active notifications.
                      </div>
                    ) : (
                      notifications.map((n) => {
                        const isUnread = !readIds.includes(n.notification_id);
                        return (
                          <button
                            key={n.notification_id}
                            type="button"
                            onClick={() => handleNotificationClick(n)}
                            className={`w-full text-left rounded-xl p-2.5 text-xs transition hover:border-blue-300 hover:bg-sky-100/70 dark:hover:bg-sky-900/50 ${
                              isUnread
                                ? "bg-sky-50 border border-sky-100 dark:bg-sky-950/60 dark:border-sky-400/20"
                                : "bg-slate-50/70 border border-transparent dark:bg-navy-800/60"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2 font-bold text-slate-900 dark:text-white">
                              <span className="truncate">{n.title}</span>
                              <span className="text-[10px] font-semibold uppercase text-sky-600 dark:text-sky-300">
                                {n.priority}
                              </span>
                            </div>
                            <p className="mt-0.5 text-[11px] text-slate-600 dark:text-slate-300">
                              {n.detail}
                            </p>
                          </button>
                        );
                      })
                    )}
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
                title={officerName}
                className="flex items-center justify-center rounded-full border border-sky-200 bg-white p-1 shadow-sm transition hover:border-sky-300 hover:bg-sky-50/70 dark:border-sky-400/25 dark:bg-navy-900 dark:hover:bg-navy-800"
                aria-label="User profile"
              >
                <div className="relative flex h-8 w-8 items-center justify-center rounded-full bg-gradient-to-br from-blue-700 via-blue-600 to-sky-400 text-xs font-extrabold text-white shadow-inner">
                  {initials}
                  <span className="absolute -bottom-0.5 -right-0.5 h-2.5 w-2.5 rounded-full bg-emerald-400 ring-2 ring-white dark:ring-navy-900" />
                </div>
              </button>

              {profileOpen && (
                <div className="dark-popover absolute right-0 mt-2 w-64 rounded-2xl border border-sky-100 bg-white p-3 shadow-xl z-40">
                  <div className="flex items-center gap-3 border-b border-sky-100 dark:border-sky-400/15 pb-3 px-1">
                    <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-blue-700 to-sky-400 text-sm font-extrabold text-white">
                      {initials}
                    </div>
                    <div className="min-w-0">
                      <div className="truncate text-sm font-bold text-slate-900 dark:text-white">
                        {officerName}
                      </div>
                      <div className="truncate text-xs text-slate-500 dark:text-slate-400">{officerEmail}</div>
                      <div className="text-[10px] font-semibold text-blue-600 dark:text-sky-400">
                        {officerLabel} · Credit Decision Officer
                      </div>
                    </div>
                  </div>
                  <div className="mt-2 space-y-1">
                    <Link
                      to="/dashboard"
                      onClick={() => setProfileOpen(false)}
                      className="flex items-center gap-2 rounded-xl px-2.5 py-2 text-xs font-medium text-slate-700 hover:bg-sky-50 hover:text-blue-700 dark:text-slate-200 dark:hover:bg-navy-800"
                    >
                      <User className="h-3.5 w-3.5 text-sky-600 dark:text-sky-400" />
                      Officer Dashboard
                    </Link>
                    <Link
                      to="/"
                      onClick={() => setProfileOpen(false)}
                      className="flex items-center gap-2 rounded-xl px-2.5 py-2 text-xs font-medium text-slate-700 hover:bg-sky-50 hover:text-blue-700 dark:text-slate-200 dark:hover:bg-navy-800"
                    >
                      <Home className="h-3.5 w-3.5 text-sky-600 dark:text-sky-400" />
                      Public Homepage
                    </Link>
                    <button
                      type="button"
                      onClick={handleSignOut}
                      className="flex w-full items-center gap-2 rounded-xl px-2.5 py-2 text-xs font-semibold text-rose-600 hover:bg-rose-50 dark:text-rose-400 dark:hover:bg-rose-950/40 text-left"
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
        <UpcomingTaskToast />
      </div>
    </div>
  );
}

import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Bell,
  CheckCircle2,
  Database,
  Globe,
  Lock,
  LogOut,
  Moon,
  Palette,
  Settings,
  ShieldCheck,
  Sliders,
  Sun,
  User,
  UserCog,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useLoanCase } from "../context/LoanCaseContext";
import { useTheme } from "../context/ThemeContext";

const PREFS_STORAGE_KEY = "finsight_officer_settings";

type SettingsTab =
  | "profile"
  | "security"
  | "notifications"
  | "appearance"
  | "regional"
  | "workspace";

const SETTINGS_TABS: { id: SettingsTab; label: string }[] = [
  { id: "profile", label: "My Profile" },
  { id: "security", label: "Security" },
  { id: "notifications", label: "Notifications" },
  { id: "appearance", label: "Appearance" },
  { id: "regional", label: "Regional" },
  { id: "workspace", label: "Workspace" },
];

interface OfficerPreferences {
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

function loadPreferences(): OfficerPreferences {
  try {
    const raw = localStorage.getItem(PREFS_STORAGE_KEY);
    if (raw) {
      return {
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
        ...JSON.parse(raw),
      };
    }
  } catch {
    // ignore
  }
  return {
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
}

export default function SettingsSection() {
  const navigate = useNavigate();
  const { user, isAdmin, signOut } = useAuth();
  const { dbStatus } = useLoanCase();
  const { isDark, toggleTheme } = useTheme();

  const [activeTab, setActiveTab] = useState<SettingsTab>("profile");
  const [prefs, setPrefs] = useState<OfficerPreferences>(() => loadPreferences());
  const [saved, setSaved] = useState(false);

  function updatePref<K extends keyof OfficerPreferences>(
    key: K,
    value: OfficerPreferences[K]
  ) {
    setPrefs((prev) => {
      const next = { ...prev, [key]: value };
      try {
        localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // ignore
      }
      return next;
    });
    setSaved(true);
    window.setTimeout(() => setSaved(false), 2000);
  }

  function handleSignOut() {
    signOut();
    navigate("/");
  }

  return (
    <section
      id="officer-settings"
      className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm space-y-5 sm:p-7"
    >
      {/* Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
            <Settings className="h-3.5 w-3.5" />
            Settings
          </span>
          <h2 className="mt-2 text-xl font-bold text-slate-900">
            Account &amp; Portal Settings
          </h2>
          <p className="mt-1 text-xs text-slate-500">Manage your account preferences.</p>
        </div>

        {saved && (
          <div className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-1.5 text-xs font-semibold text-emerald-700 self-start sm:self-auto">
            <CheckCircle2 className="h-3.5 w-3.5" />
            Preferences saved
          </div>
        )}
      </div>

      {/* Horizontal Pill Tabs */}
      <div className="flex flex-wrap items-center gap-2 border-b border-sky-100 pb-4">
        {SETTINGS_TABS.map((tab) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`rounded-full px-4 py-1.5 text-xs font-semibold transition ${
                isActive
                  ? "bg-blue-700 text-white shadow-sm"
                  : "border border-sky-200 bg-white text-slate-700 hover:bg-sky-50"
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Tab Content */}
      {activeTab === "profile" && (
        <div className="rounded-xl border border-sky-100 bg-sky-50/30 p-5 space-y-5">
          <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <User className="h-4 w-4 text-blue-700" />
            My Profile
          </div>

          <div className="space-y-4">
            <div className="space-y-1.5">
              <label className="block text-xs font-semibold text-slate-700">
                Full name
              </label>
              <input
                type="text"
                readOnly
                value={user?.fullName || "Senior Credit Officer"}
                className="w-full rounded-full border border-slate-200 bg-white px-4 py-2.5 text-sm text-slate-900 focus:outline-none"
              />
            </div>

            <div className="space-y-1.5">
              <label className="block text-xs font-semibold text-slate-700">
                Employee ID
              </label>
              <input
                type="text"
                disabled
                value={user?.officerId || "BO-1042"}
                className="w-full rounded-full border border-slate-200 bg-slate-100 px-4 py-2.5 text-sm text-slate-500 cursor-not-allowed"
              />
            </div>

            <div className="space-y-1.5">
              <label className="block text-xs font-semibold text-slate-700">
                Official email
              </label>
              <input
                type="email"
                readOnly
                value={user?.email || "officer@finsightbank.com"}
                className="w-full rounded-full border border-slate-200 bg-white px-4 py-2.5 text-sm text-slate-900 focus:outline-none"
              />
            </div>

            <div className="space-y-1.5">
              <label className="block text-xs font-semibold text-slate-700">
                Department
              </label>
              <input
                type="text"
                value={prefs.department}
                onChange={(e) => updatePref("department", e.target.value)}
                className="w-full rounded-full border border-slate-200 bg-white px-4 py-2.5 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>

            <div className="space-y-1.5">
              <label className="block text-xs font-semibold text-slate-700">
                Branch
              </label>
              <input
                type="text"
                value={prefs.branch}
                onChange={(e) => updatePref("branch", e.target.value)}
                className="w-full rounded-full border border-slate-200 bg-white px-4 py-2.5 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-sky-100 pt-4">
            <span className="text-[11px] text-slate-500">
              Identity and Employee ID are managed by your bank administrator.
            </span>
            <button
              type="button"
              onClick={handleSignOut}
              className="inline-flex items-center gap-1.5 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2 text-xs font-semibold text-rose-700 transition hover:bg-rose-100"
            >
              <LogOut className="h-3.5 w-3.5" />
              Sign Out
            </button>
          </div>
        </div>
      )}

      {activeTab === "security" && (
        <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-5 space-y-4">
          <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <Lock className="h-4 w-4 text-blue-700" />
            Security &amp; Session Access
          </div>

          <div className="space-y-2.5 text-xs">
            <div className="flex items-center justify-between rounded-xl border border-sky-100 bg-white p-4">
              <div>
                <div className="font-bold text-slate-900">Authentication Status</div>
                <div className="text-[11px] text-slate-500">
                  Signed in via institutional bank officer credentials
                </div>
              </div>
              <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-[11px] font-bold text-emerald-700">
                Active Session
              </span>
            </div>

            <div className="flex items-center justify-between rounded-xl border border-sky-100 bg-white p-4">
              <div>
                <div className="font-bold text-slate-900">Password &amp; Credential Reset</div>
                <div className="text-[11px] text-slate-500">
                  Contact an Administrator to rotate or reset your officer password
                </div>
              </div>
              <span className="rounded-full border border-sky-200 bg-sky-50 px-2.5 py-0.5 text-[11px] font-semibold text-blue-800">
                Admin Managed
              </span>
            </div>
          </div>
        </div>
      )}

      {activeTab === "notifications" && (
        <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-5 space-y-4">
          <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <Bell className="h-4 w-4 text-blue-700" />
            Notification Preferences
          </div>

          <div className="space-y-2.5">
            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-sky-100 bg-white p-3.5">
              <div>
                <div className="text-xs font-bold text-slate-900">High-Risk Applicant Alerts</div>
                <div className="text-[11px] text-slate-500">
                  Flag screened applicants exceeding default risk policy threshold
                </div>
              </div>
              <input
                type="checkbox"
                checked={prefs.highRiskAlerts}
                onChange={() => updatePref("highRiskAlerts", !prefs.highRiskAlerts)}
                className="h-4 w-4 rounded border-sky-300 text-blue-700 focus:ring-blue-600"
              />
            </label>

            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-sky-100 bg-white p-3.5">
              <div>
                <div className="text-xs font-bold text-slate-900">Pending Case Reminders</div>
                <div className="text-[11px] text-slate-500">
                  Remind when Step 2 or Step 3 supporting checks remain pending
                </div>
              </div>
              <input
                type="checkbox"
                checked={prefs.pendingCaseReminders}
                onChange={() =>
                  updatePref("pendingCaseReminders", !prefs.pendingCaseReminders)
                }
                className="h-4 w-4 rounded border-sky-300 text-blue-700 focus:ring-blue-600"
              />
            </label>

            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-sky-100 bg-white p-3.5">
              <div>
                <div className="text-xs font-bold text-slate-900">System Announcements</div>
                <div className="text-[11px] text-slate-500">
                  Receive policy updates and notices broadcast by administrators
                </div>
              </div>
              <input
                type="checkbox"
                checked={prefs.systemAnnouncements}
                onChange={() =>
                  updatePref("systemAnnouncements", !prefs.systemAnnouncements)
                }
                className="h-4 w-4 rounded border-sky-300 text-blue-700 focus:ring-blue-600"
              />
            </label>
          </div>
        </div>
      )}

      {activeTab === "appearance" && (
        <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-5 space-y-4">
          <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <Palette className="h-4 w-4 text-blue-700" />
            Appearance
          </div>

          <div className="space-y-2.5">
            <div className="flex items-center justify-between rounded-xl border border-sky-100 bg-white p-3.5">
              <div>
                <div className="text-xs font-bold text-slate-900">Interface Theme</div>
                <div className="text-[11px] text-slate-500">
                  Switch between light banking mode and dark mode
                </div>
              </div>
              <button
                type="button"
                onClick={toggleTheme}
                className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-sky-50 px-3 py-1.5 text-xs font-semibold text-blue-800 transition hover:bg-sky-100"
              >
                {isDark ? (
                  <>
                    <Sun className="h-3.5 w-3.5 text-amber-500" />
                    Light Mode
                  </>
                ) : (
                  <>
                    <Moon className="h-3.5 w-3.5 text-blue-700" />
                    Dark Mode
                  </>
                )}
              </button>
            </div>

            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-sky-100 bg-white p-3.5">
              <div>
                <div className="text-xs font-bold text-slate-900">Compact Queue Table Rows</div>
                <div className="text-[11px] text-slate-500">
                  Display denser rows in Loan Applications Queue
                </div>
              </div>
              <input
                type="checkbox"
                checked={prefs.compactQueueRows}
                onChange={() => updatePref("compactQueueRows", !prefs.compactQueueRows)}
                className="h-4 w-4 rounded border-sky-300 text-blue-700 focus:ring-blue-600"
              />
            </label>
          </div>
        </div>
      )}

      {activeTab === "regional" && (
        <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-5 space-y-4">
          <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <Globe className="h-4 w-4 text-blue-700" />
            Regional &amp; Formatting
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            <div className="rounded-xl border border-sky-100 bg-white p-3.5 space-y-1.5">
              <label className="block text-[11px] font-semibold text-slate-600">
                Currency Display
              </label>
              <select
                value={prefs.currencyFormat}
                onChange={(e) =>
                  updatePref("currencyFormat", e.target.value as "LKR" | "USD")
                }
                className="w-full rounded-lg border border-sky-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                <option value="LKR">LKR (Sri Lankan Rupee)</option>
                <option value="USD">USD (US Dollar)</option>
              </select>
            </div>

            <div className="rounded-xl border border-sky-100 bg-white p-3.5 space-y-1.5">
              <label className="block text-[11px] font-semibold text-slate-600">
                Date Format
              </label>
              <select
                value={prefs.dateFormat}
                onChange={(e) =>
                  updatePref(
                    "dateFormat",
                    e.target.value as "DD/MM/YYYY" | "YYYY-MM-DD"
                  )
                }
                className="w-full rounded-lg border border-sky-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                <option value="DD/MM/YYYY">DD/MM/YYYY</option>
                <option value="YYYY-MM-DD">YYYY-MM-DD</option>
              </select>
            </div>

            <div className="rounded-xl border border-sky-100 bg-white p-3.5 space-y-1.5">
              <label className="block text-[11px] font-semibold text-slate-600">
                Branch Time Zone
              </label>
              <select
                value={prefs.timeZone}
                onChange={(e) => updatePref("timeZone", e.target.value)}
                className="w-full rounded-lg border border-sky-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                <option value="Asia/Colombo (UTC+05:30)">Asia/Colombo (UTC+05:30)</option>
                <option value="UTC (UTC+00:00)">UTC (UTC+00:00)</option>
              </select>
            </div>
          </div>
        </div>
      )}

      {activeTab === "workspace" && (
        <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-5 space-y-4">
          <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
            <Sliders className="h-4 w-4 text-blue-700" />
            Workspace &amp; Banking Storage
          </div>

          <label className="flex cursor-pointer items-center justify-between rounded-xl border border-sky-100 bg-white p-3.5">
            <div>
              <div className="text-xs font-bold text-slate-900">
                Require Underwriting Checklist Review
              </div>
              <div className="text-[11px] text-slate-500">
                Highlight incomplete 3-step checks before recording final loan decisions
              </div>
            </div>
            <input
              type="checkbox"
              checked={prefs.requireChecklistConfirmation}
              onChange={() =>
                updatePref(
                  "requireChecklistConfirmation",
                  !prefs.requireChecklistConfirmation
                )
              }
              className="h-4 w-4 rounded border-sky-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <div className="rounded-xl border border-sky-100 bg-white p-4 space-y-2 text-xs">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 font-semibold text-slate-700">
                <Database className="h-3.5 w-3.5 text-blue-700" />
                PostgreSQL Storage
              </span>
              <span
                className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                  dbStatus?.connected
                    ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                    : "bg-amber-50 text-amber-800 border border-amber-200"
                }`}
              >
                {dbStatus?.connected ? "Connected" : "Local Mode"}
              </span>
            </div>
            <p className="text-[11px] text-slate-500">
              {dbStatus?.connected
                ? "Loan dossiers, underwriting decisions, and audit logs are persisted to PostgreSQL."
                : "Running in local browser mode. Connect PostgreSQL from the Dashboard or backend .env for central persistence."}
            </p>
          </div>

          <div className="rounded-xl border border-sky-100 bg-white p-4 flex items-start gap-2.5 text-xs text-slate-600">
            <ShieldCheck className="h-4 w-4 shrink-0 text-blue-700 mt-0.5" />
            <span>
              <strong className="text-slate-900">Human-Led Decision Policy:</strong> AI risk,
              inclusion, and well-being scores are advisory only. Final credit approval remains
              with the authorized bank officer.
            </span>
          </div>

          {isAdmin && (
            <div className="flex flex-wrap gap-2 pt-1">
              <Link
                to="/admin/users"
                className="inline-flex items-center gap-1.5 rounded-xl bg-blue-700 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-blue-800"
              >
                <UserCog className="h-3.5 w-3.5" />
                Manage Officer Accounts
              </Link>
              <Link
                to="/admin/notifications"
                className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-white px-3.5 py-2 text-xs font-semibold text-blue-800 transition hover:bg-sky-50"
              >
                <Bell className="h-3.5 w-3.5" />
                Manage Notifications
              </Link>
            </div>
          )}
        </div>
      )}
    </section>
  );
}

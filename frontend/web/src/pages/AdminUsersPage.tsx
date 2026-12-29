import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Check,
  Copy,
  KeyRound,
  Lock,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  UserCheck,
  UserPlus,
  Users,
  UserX,
} from "lucide-react";
import { apiDelete, apiGet, apiPatch, apiPost } from "../api/client";
import {
  extractHonorificTitle,
  formatNameWithTitle,
  getLocalAccounts,
  LocalAccountRecord,
  OfficerTitle,
  saveLocalAccounts,
  stripHonorificTitle,
  useAuth,
} from "../context/AuthContext";
import { useLoanCase } from "../context/LoanCaseContext";
import MetricCard from "../components/MetricCard";

interface OfficerRow {
  officer_id: string;
  email: string;
  full_name: string;
  branch_code: string;
  role: string;
  is_active: boolean;
  created_at: string;
}

function generateTempPassword(): string {
  const chars = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789";
  let out = "Bank#";
  for (let i = 0; i < 6; i++) {
    out += chars[Math.floor(Math.random() * chars.length)];
  }
  return out;
}

function generateUniqueLocalOfficerId(existing: { officer_id: string }[]): string {
  const existingSet = new Set(existing.map((o) => o.officer_id));
  let maxNum = 1042;
  for (const oid of existingSet) {
    if (oid.startsWith("BO-")) {
      const n = Number(oid.slice(3));
      if (Number.isInteger(n) && n > maxNum) maxNum = n;
    }
  }
  let candidate = maxNum + 1;
  while (existingSet.has(`BO-${candidate}`)) {
    candidate += 1;
  }
  return `BO-${candidate}`;
}

function slugifyEmailUser(name: string): string {
  return stripHonorificTitle(name)
    .toLowerCase()
    .replace(/[^a-z0-9\s.]/g, "")
    .replace(/\s+/g, ".")
    .replace(/\.+/g, ".")
    .replace(/^\.|\.$/g, "");
}

export default function AdminUsersPage() {
  const { user, isAdmin } = useAuth();
  const { dbStatus } = useLoanCase();

  const [officers, setOfficers] = useState<OfficerRow[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Create officer form state
  const [officerId, setOfficerId] = useState("BO-1043");
  const [title, setTitle] = useState<OfficerTitle>("Mr.");
  const [fullName, setFullName] = useState("");
  const [emailUser, setEmailUser] = useState("");
  const [emailEditedManually, setEmailEditedManually] = useState(false);
  const [branchCode, setBranchCode] = useState("HQ-001");
  const [role, setRole] = useState("Credit Decision Officer");
  const [tempPassword, setTempPassword] = useState(generateTempPassword);
  const [creating, setCreating] = useState(false);

  // Issued credentials box
  const [issuedCreds, setIssuedCreds] = useState<{
    officer_id: string;
    full_name: string;
    email: string;
    password: string;
    branch_code: string;
    role: string;
  } | null>(null);
  const [copied, setCopied] = useState(false);

  const usingPostgres = Boolean(dbStatus?.connected && user?.authMode === "postgres");

  const loadOfficers = useCallback(async () => {
    if (!isAdmin || !user) return;
    setLoading(true);
    setError(null);
    try {
      if (usingPostgres) {
        const res = await apiGet<{ officers: OfficerRow[] }>("/api/banking/admin/officers", {
          "X-Officer-Id": user.officerId,
        });
        const list = res.officers || [];
        setOfficers(list);
        try {
          const nextRes = await apiGet<{ officer_id: string }>("/api/banking/admin/next-officer-id", {
            "X-Officer-Id": user.officerId,
          });
          setOfficerId(nextRes.officer_id);
        } catch {
          setOfficerId(generateUniqueLocalOfficerId(list));
        }
      } else {
        const list = getLocalAccounts().map((a) => ({
          officer_id: a.officer_id,
          email: a.email,
          full_name: a.full_name,
          branch_code: a.branch_code,
          role: a.role,
          is_active: a.is_active,
          created_at: a.created_at,
        }));
        setOfficers(list);
        setOfficerId(generateUniqueLocalOfficerId(list));
      }
    } catch (err: any) {
      setError(err.message || "Failed to load officer accounts.");
    } finally {
      setLoading(false);
    }
  }, [isAdmin, user, usingPostgres]);

  useEffect(() => {
    loadOfficers();
  }, [loadOfficers]);

  if (!isAdmin) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-16 sm:px-6 lg:px-8">
        <div className="rounded-3xl border border-rose-200 bg-rose-50 p-8 text-center space-y-4">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-rose-100 text-rose-700">
            <Lock className="h-6 w-6" />
          </div>
          <h1 className="text-xl font-bold text-slate-900">Admin Authorization Required</h1>
          <p className="text-sm text-slate-600">
            User Management is restricted to System Administrators. Bank Officers should use the
            Loan Approval Dashboard.
          </p>
          <Link
            to="/dashboard"
            className="inline-flex items-center rounded-xl bg-blue-700 px-5 py-2.5 text-sm font-bold text-white hover:bg-blue-800"
          >
            Go to Loan Approval Dashboard
          </Link>
        </div>
      </div>
    );
  }

  async function handleCreateOfficer(e: React.FormEvent) {
    e.preventDefault();
    if (!user) return;
    setError(null);
    const localPart = emailUser.trim().replace(/@.*$/, "").toLowerCase();
    if (!localPart) {
      setError("Please enter an email username before @finsightbank.com.");
      return;
    }
    const fullEmail = `${localPart}@finsightbank.com`;

    const displayFullName = formatNameWithTitle(title, fullName);
    if (!displayFullName) {
      setError("Please enter the officer's full name.");
      return;
    }

    setCreating(true);
    try {
      let createdId = officerId;
      if (usingPostgres) {
        const created = await apiPost<{ officer: OfficerRow }>(
          "/api/banking/admin/officers",
          {
            officer_id: null,
            email: fullEmail,
            full_name: displayFullName,
            branch_code: branchCode,
            role,
            password: tempPassword,
          },
          { "X-Officer-Id": user.officerId }
        );
        createdId = created.officer.officer_id;
      } else {
        const current = getLocalAccounts();
        const dupEmail = current.some(
          (a) => a.email.toLowerCase() === fullEmail
        );
        if (dupEmail) {
          throw new Error("An account with that Bank Email already exists.");
        }
        createdId = generateUniqueLocalOfficerId(current);
        const nextRow: LocalAccountRecord = {
          officer_id: createdId,
          email: fullEmail,
          full_name: displayFullName,
          branch_code: branchCode.trim() || "HQ-001",
          role,
          password: tempPassword,
          is_active: true,
          created_at: new Date().toISOString(),
        };
        saveLocalAccounts([nextRow, ...current]);
      }

      setIssuedCreds({
        officer_id: createdId,
        full_name: displayFullName,
        email: fullEmail,
        password: tempPassword,
        branch_code: branchCode.trim() || "HQ-001",
        role,
      });
      setCopied(false);

      setTitle("Mr.");
      setFullName("");
      setEmailUser("");
      setEmailEditedManually(false);
      setTempPassword(generateTempPassword());
      await loadOfficers();
    } catch (err: any) {
      setError(err.message || "Could not create officer account.");
    } finally {
      setCreating(false);
    }
  }

  async function handleToggleActive(row: OfficerRow) {
    if (!user) return;
    setError(null);
    try {
      if (usingPostgres) {
        await apiPatch(
          `/api/banking/admin/officers/${encodeURIComponent(row.officer_id)}/status`,
          { is_active: !row.is_active },
          { "X-Officer-Id": user.officerId }
        );
      } else {
        const updated = getLocalAccounts().map((a) =>
          a.officer_id === row.officer_id ? { ...a, is_active: !a.is_active } : a
        );
        saveLocalAccounts(updated);
      }
      await loadOfficers();
    } catch (err: any) {
      setError(err.message);
    }
  }

  async function handleUpdateTitle(row: OfficerRow, nextTitle: OfficerTitle) {
    if (!user) return;
    setError(null);
    const updatedName = nextTitle
      ? formatNameWithTitle(nextTitle, row.full_name)
      : stripHonorificTitle(row.full_name);
    try {
      if (usingPostgres) {
        await apiPatch(
          `/api/banking/admin/officers/${encodeURIComponent(row.officer_id)}/title`,
          { title: nextTitle },
          { "X-Officer-Id": user.officerId }
        );
      } else {
        const updated = getLocalAccounts().map((a) =>
          a.officer_id === row.officer_id ? { ...a, full_name: updatedName } : a
        );
        saveLocalAccounts(updated);
      }
      await loadOfficers();
    } catch (err: any) {
      setError(err.message || "Could not update officer title.");
    }
  }

  async function handleResetPassword(row: OfficerRow) {
    if (!user) return;
    setError(null);
    const nextPass = generateTempPassword();
    try {
      if (usingPostgres) {
        await apiPost(
          `/api/banking/admin/officers/${encodeURIComponent(row.officer_id)}/reset-password`,
          { new_password: nextPass },
          { "X-Officer-Id": user.officerId }
        );
      } else {
        const updated = getLocalAccounts().map((a) =>
          a.officer_id === row.officer_id ? { ...a, password: nextPass } : a
        );
        saveLocalAccounts(updated);
      }
      setIssuedCreds({
        officer_id: row.officer_id,
        full_name: row.full_name,
        email: row.email,
        password: nextPass,
        branch_code: row.branch_code,
        role: row.role,
      });
      setCopied(false);
    } catch (err: any) {
      setError(err.message);
    }
  }

  async function handleRemoveOfficer(row: OfficerRow) {
    if (!user) return;
    const confirmed = window.confirm(
      `Remove officer ${row.officer_id} (${row.full_name}) permanently from the database?`
    );
    if (!confirmed) return;

    setError(null);
    try {
      if (usingPostgres) {
        await apiDelete(`/api/banking/admin/officers/${encodeURIComponent(row.officer_id)}`, {
          "X-Officer-Id": user.officerId,
        });
      } else {
        saveLocalAccounts(getLocalAccounts().filter((a) => a.officer_id !== row.officer_id));
      }
      if (issuedCreds?.officer_id === row.officer_id) {
        setIssuedCreds(null);
      }
      await loadOfficers();
    } catch (err: any) {
      setError(err.message || "Could not remove officer account.");
    }
  }

  function copyCredentials() {
    if (!issuedCreds) return;
    const text = [
      "FinSight AI — Bank Officer Portal Credentials",
      `Name: ${issuedCreds.full_name}`,
      `Officer ID: ${issuedCreds.officer_id}`,
      `Email: ${issuedCreds.email}`,
      `Temporary Password: ${issuedCreds.password}`,
      `Branch: ${issuedCreds.branch_code} | Role: ${issuedCreds.role}`,
      `Portal URL: ${window.location.origin}`,
    ].join("\n");
    navigator.clipboard?.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2500);
  }

  const officerAccounts = officers.filter((o) => o.role !== "Admin");
  const activeCount = officerAccounts.filter((o) => o.is_active).length;

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      {/* Header Banner */}
      <div className="dashboard-banner rounded-3xl border border-sky-200/80 bg-gradient-to-r from-white via-sky-50 to-blue-100/75 px-6 py-7 shadow-sm sm:px-8">
        <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div className="space-y-1.5">
            <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-xs font-bold uppercase tracking-wider text-blue-800">
              <ShieldCheck className="h-3.5 w-3.5 text-blue-600" />
              System Administrator · User Provisioning
            </span>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
              Bank Officer User Management
            </h1>
            <p className="text-sm text-slate-600">
              Create authorized Bank Officer accounts, issue temporary login credentials, and
              manage active access across branches.
            </p>
          </div>
          <button
            type="button"
            onClick={loadOfficers}
            className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-4 py-2 text-xs font-bold text-blue-700 hover:bg-sky-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh Directory
          </button>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Provisioned Officers"
          value={officerAccounts.length}
          tone="blue"
          icon={<Users className="h-4 w-4" />}
        />
        <MetricCard
          label="Active Accounts"
          value={activeCount}
          tone="emerald"
          icon={<UserCheck className="h-4 w-4" />}
        />
        <MetricCard
          label="Disabled Accounts"
          value={officerAccounts.length - activeCount}
          tone="amber"
          icon={<UserX className="h-4 w-4" />}
        />
        <MetricCard
          label="Auth Storage"
          value={usingPostgres ? "PostgreSQL" : "Local Store"}
          subtext={usingPostgres ? "Synced to officers table" : "Connect Postgres to sync DB"}
          tone="sky"
          icon={<ShieldCheck className="h-4 w-4" />}
        />
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          <ShieldAlert className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Create Officer Form + Credentials Box */}
      <div className="grid gap-6 lg:grid-cols-12">
        <form
          onSubmit={handleCreateOfficer}
          className="lg:col-span-7 rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4"
        >
          <div className="flex items-center gap-2 border-b border-sky-100 pb-3">
            <UserPlus className="h-5 w-5 text-blue-600" />
            <h2 className="text-base font-bold text-slate-900">
              Create New Bank Officer Account
            </h2>
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">
                Officer ID (Auto-Generated Unique)
              </label>
              <input
                type="text"
                readOnly
                value={officerId}
                className="w-full rounded-xl border border-sky-200 bg-sky-50/70 px-3 py-2 text-sm font-mono font-bold text-blue-700 cursor-not-allowed"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">
                Title &amp; Full Name *
              </label>
              <div className="flex gap-2">
                <select
                  aria-label="Officer Title"
                  value={title}
                  onChange={(e) => setTitle(e.target.value as OfficerTitle)}
                  className="w-24 shrink-0 rounded-xl border border-sky-200 bg-sky-50/50 px-2.5 py-2 text-sm font-semibold text-slate-700"
                >
                  <option value="Mr.">Mr.</option>
                  <option value="Ms.">Ms.</option>
                  <option value="">None</option>
                </select>
                <input
                  type="text"
                  required
                  value={fullName}
                  onChange={(e) => {
                    const val = e.target.value;
                    setFullName(val);
                    if (!emailEditedManually) {
                      setEmailUser(slugifyEmailUser(val));
                    }
                  }}
                  placeholder="e.g. John Silva (greeting: Mr. John)"
                  className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm"
                />
              </div>
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">
                Bank Email (@finsightbank.com) *
              </label>
              <div className="flex overflow-hidden rounded-xl border border-sky-200 bg-sky-50/30 focus-within:border-blue-500">
                <input
                  type="text"
                  required
                  value={emailUser}
                  onChange={(e) => {
                    setEmailEditedManually(true);
                    setEmailUser(e.target.value.replace(/@.*/, ""));
                  }}
                  placeholder="officer"
                  className="w-full bg-transparent px-3 py-2 text-sm focus:outline-none"
                />
                <span className="flex items-center border-l border-sky-200 bg-sky-100/70 px-3 text-xs font-bold text-blue-800 whitespace-nowrap">
                  @finsightbank.com
                </span>
              </div>
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">
                Branch Code *
              </label>
              <input
                type="text"
                required
                value={branchCode}
                onChange={(e) => setBranchCode(e.target.value)}
                placeholder="HQ-001"
                className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">Role *</label>
              <select
                value={role}
                onChange={(e) => setRole(e.target.value)}
                className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm"
              >
                <option value="Credit Decision Officer">Credit Decision Officer</option>
                <option value="Senior Credit Officer">Senior Credit Officer</option>
                <option value="Branch Underwriter">Branch Underwriter</option>
              </select>
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">
                Temporary Password *
              </label>
              <div className="flex gap-2">
                <input
                  type="text"
                  required
                  value={tempPassword}
                  onChange={(e) => setTempPassword(e.target.value)}
                  className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm font-mono"
                />
                <button
                  type="button"
                  onClick={() => setTempPassword(generateTempPassword())}
                  className="shrink-0 rounded-xl border border-sky-200 bg-sky-50 px-3 py-2 text-xs font-semibold text-blue-700 hover:bg-sky-100"
                >
                  Generate
                </button>
              </div>
            </div>
          </div>

          <div className="flex justify-end pt-2">
            <button
              type="submit"
              disabled={creating}
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-5 py-2.5 text-sm font-bold text-white shadow-md hover:from-blue-800 hover:to-sky-600 disabled:opacity-60"
            >
              <UserPlus className="h-4 w-4" />
              {creating ? "Creating Officer..." : "Create Officer & Issue Credentials"}
            </button>
          </div>
        </form>

        {/* Issued Credentials Card */}
        <div className="lg:col-span-5 bg-card-ice rounded-3xl border border-sky-200 p-6 shadow-sm flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <div className="flex items-center gap-2">
              <KeyRound className="h-5 w-5 text-blue-600" />
              <h2 className="text-base font-bold text-slate-900">
                Credentials Ready to Send
              </h2>
            </div>

            {issuedCreds ? (
              <div className="rounded-2xl border border-sky-200 bg-white p-4 space-y-2 text-xs">
                <div>
                  <span className="text-slate-500">Officer Name:</span>{" "}
                  <strong className="text-slate-900">{issuedCreds.full_name}</strong>
                </div>
                <div>
                  <span className="text-slate-500">Officer ID:</span>{" "}
                  <strong className="font-mono text-blue-700">{issuedCreds.officer_id}</strong>
                </div>
                <div>
                  <span className="text-slate-500">Email:</span>{" "}
                  <strong className="text-slate-900">{issuedCreds.email}</strong>
                </div>
                <div>
                  <span className="text-slate-500">Temporary Password:</span>{" "}
                  <strong className="font-mono text-emerald-700">{issuedCreds.password}</strong>
                </div>
                <div>
                  <span className="text-slate-500">Branch / Role:</span>{" "}
                  <span className="text-slate-700">
                    {issuedCreds.branch_code} · {issuedCreds.role}
                  </span>
                </div>
              </div>
            ) : (
              <p className="text-xs leading-relaxed text-slate-600">
                Create a Bank Officer account or click <strong>Reset Password</strong> in the
                table below to generate shareable login credentials to send to that officer.
              </p>
            )}
          </div>

          {issuedCreds && (
            <button
              type="button"
              onClick={copyCredentials}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-blue-700 px-4 py-2.5 text-xs font-bold text-white hover:bg-blue-800"
            >
              {copied ? <Check className="h-4 w-4" /> : <Copy className="h-4 w-4" />}
              {copied ? "Copied Credentials to Clipboard" : "Copy Credentials to Send"}
            </button>
          )}
        </div>
      </div>

      {/* Officers Directory Table */}
      <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
        <h2 className="text-base font-bold text-slate-900">Bank Accounts Directory</h2>
        <div className="overflow-x-auto rounded-2xl border border-sky-100">
          <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
            <thead className="bg-sky-50/80 text-slate-700">
              <tr>
                <th className="px-4 py-3 font-bold">ID</th>
                <th className="px-4 py-3 font-bold">Name</th>
                <th className="px-4 py-3 font-bold">Email</th>
                <th className="px-4 py-3 font-bold">Branch</th>
                <th className="px-4 py-3 font-bold">Role</th>
                <th className="px-4 py-3 font-bold">Status</th>
                <th className="px-4 py-3 font-bold text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {officers.map((row) => (
                <tr key={row.officer_id} className="hover:bg-sky-50/30">
                  <td className="px-4 py-3 font-mono font-bold text-slate-900">
                    {row.officer_id}
                  </td>
                  <td className="px-4 py-3 font-semibold text-slate-800">
                    <div className="flex items-center gap-2">
                      {row.role !== "Admin" && (
                        <select
                          aria-label={`Title for ${row.full_name}`}
                          value={extractHonorificTitle(row.full_name)}
                          onChange={(e) => handleUpdateTitle(row, e.target.value as OfficerTitle)}
                          className="rounded-lg border border-sky-200 bg-sky-50/70 px-1.5 py-0.5 text-[11px] font-bold text-blue-800"
                        >
                          <option value="">—</option>
                          <option value="Mr.">Mr.</option>
                          <option value="Ms.">Ms.</option>
                        </select>
                      )}
                      <span>{row.full_name}</span>
                    </div>
                  </td>
                  <td className="px-4 py-3 text-slate-600">{row.email}</td>
                  <td className="px-4 py-3 text-slate-600">{row.branch_code}</td>
                  <td className="px-4 py-3">
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                        row.role === "Admin"
                          ? "bg-blue-100 text-blue-800"
                          : "bg-sky-100 text-sky-800"
                      }`}
                    >
                      {row.role}
                    </span>
                  </td>
                  <td className="px-4 py-3">
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                        row.is_active
                          ? "bg-emerald-100 text-emerald-800"
                          : "bg-rose-100 text-rose-800"
                      }`}
                    >
                      {row.is_active ? "Active" : "Disabled"}
                    </span>
                  </td>
                  <td className="px-4 py-3 text-right space-x-2 whitespace-nowrap">
                    {row.role !== "Admin" && (
                      <>
                        <button
                          type="button"
                          onClick={() => handleResetPassword(row)}
                          className="rounded-lg border border-sky-200 bg-sky-50 px-2.5 py-1 text-[11px] font-semibold text-blue-700 hover:bg-sky-100"
                        >
                          Reset Password
                        </button>
                        <button
                          type="button"
                          onClick={() => handleToggleActive(row)}
                          className={`rounded-lg px-2.5 py-1 text-[11px] font-bold text-white ${
                            row.is_active
                              ? "bg-amber-600 hover:bg-amber-700"
                              : "bg-emerald-600 hover:bg-emerald-700"
                          }`}
                        >
                          {row.is_active ? "Disable" : "Activate"}
                        </button>
                        <button
                          type="button"
                          onClick={() => handleRemoveOfficer(row)}
                          className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-2.5 py-1 text-[11px] font-bold text-white hover:bg-rose-700"
                        >
                          <Trash2 className="h-3 w-3" />
                          Remove
                        </button>
                      </>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

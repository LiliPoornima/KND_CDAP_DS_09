import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Bell,
  BellPlus,
  Lock,
  RefreshCw,
  Send,
  ShieldAlert,
  Trash2,
} from "lucide-react";
import { apiDelete, apiGet, apiPatch, apiPost } from "../api/client";
import { getLocalAccounts, useAuth } from "../context/AuthContext";
import { useLoanCase } from "../context/LoanCaseContext";
import {
  getLocalNotifications,
  NotificationRecord,
  saveLocalNotifications,
} from "../context/notificationsStore";
import MetricCard from "../components/MetricCard";

export default function AdminNotificationsPage() {
  const { user, isAdmin } = useAuth();
  const { dbStatus } = useLoanCase();

  const [notifications, setNotifications] = useState<NotificationRecord[]>([]);
  const [officerOptions, setOfficerOptions] = useState<{ id: string; name: string }[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [title, setTitle] = useState("");
  const [detail, setDetail] = useState("");
  const [targetOfficer, setTargetOfficer] = useState("ALL");
  const [priority, setPriority] = useState<"info" | "important" | "urgent">("info");
  const [submitting, setSubmitting] = useState(false);

  const usingPostgres = Boolean(dbStatus?.connected && user?.authMode === "postgres");

  const loadData = useCallback(async () => {
    if (!isAdmin || !user) return;
    setLoading(true);
    setError(null);
    try {
      if (usingPostgres) {
        const [notifRes, offRes] = await Promise.all([
          apiGet<{ notifications: NotificationRecord[] }>("/api/banking/admin/notifications", {
            "X-Officer-Id": user.officerId,
          }),
          apiGet<{ officers: any[] }>("/api/banking/admin/officers", {
            "X-Officer-Id": user.officerId,
          }),
        ]);
        setNotifications(notifRes.notifications || []);
        setOfficerOptions(
          (offRes.officers || [])
            .filter((o) => o.role !== "Admin")
            .map((o) => ({ id: o.officer_id, name: o.full_name }))
        );
      } else {
        setNotifications(getLocalNotifications());
        setOfficerOptions(
          getLocalAccounts()
            .filter((o) => o.role !== "Admin")
            .map((o) => ({ id: o.officer_id, name: o.full_name }))
        );
      }
    } catch (err: any) {
      setError(err.message || "Failed to load notifications.");
    } finally {
      setLoading(false);
    }
  }, [isAdmin, user, usingPostgres]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  if (!isAdmin) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-16 sm:px-6 lg:px-8">
        <div className="rounded-3xl border border-rose-200 bg-rose-50 p-8 text-center space-y-4">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-rose-100 text-rose-700">
            <Lock className="h-6 w-6" />
          </div>
          <h1 className="text-xl font-bold text-slate-900">Admin Authorization Required</h1>
          <p className="text-sm text-slate-600">
            Notification Management is restricted to System Administrators.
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

  async function handlePublish(e: React.FormEvent) {
    e.preventDefault();
    if (!user) return;
    setError(null);
    setSubmitting(true);
    try {
      if (usingPostgres) {
        await apiPost(
          "/api/banking/admin/notifications",
          {
            title,
            detail,
            target_officer_id: targetOfficer === "ALL" ? null : targetOfficer,
            priority,
          },
          { "X-Officer-Id": user.officerId }
        );
      } else {
        const current = getLocalNotifications();
        const nextId =
          current.reduce((max, n) => Math.max(max, n.notification_id), 0) + 1;
        const created: NotificationRecord = {
          notification_id: nextId,
          title: title.trim(),
          detail: detail.trim(),
          target_officer_id: targetOfficer === "ALL" ? null : targetOfficer,
          priority,
          created_by: user.officerId,
          is_active: true,
          created_at: new Date().toISOString(),
        };
        saveLocalNotifications([created, ...current]);
      }
      setTitle("");
      setDetail("");
      setTargetOfficer("ALL");
      setPriority("info");
      await loadData();
    } catch (err: any) {
      setError(err.message || "Could not publish notification.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleToggleActive(row: NotificationRecord) {
    if (!user) return;
    try {
      if (usingPostgres) {
        await apiPatch(
          `/api/banking/admin/notifications/${row.notification_id}/status`,
          { is_active: !row.is_active },
          { "X-Officer-Id": user.officerId }
        );
      } else {
        const updated = getLocalNotifications().map((n) =>
          n.notification_id === row.notification_id ? { ...n, is_active: !n.is_active } : n
        );
        saveLocalNotifications(updated);
      }
      await loadData();
    } catch (err: any) {
      setError(err.message);
    }
  }

  async function handleDelete(id: number) {
    if (!user) return;
    try {
      if (usingPostgres) {
        await apiDelete(`/api/banking/admin/notifications/${id}`, {
          "X-Officer-Id": user.officerId,
        });
      } else {
        saveLocalNotifications(getLocalNotifications().filter((n) => n.notification_id !== id));
      }
      await loadData();
    } catch (err: any) {
      setError(err.message);
    }
  }

  const activeCount = notifications.filter((n) => n.is_active).length;
  const urgentCount = notifications.filter((n) => n.is_active && n.priority === "urgent").length;

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      <div className="dashboard-banner rounded-3xl border border-sky-200/80 bg-gradient-to-r from-white via-sky-50 to-blue-100/75 px-6 py-7 shadow-sm sm:px-8">
        <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div className="space-y-1.5">
            <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-xs font-bold uppercase tracking-wider text-blue-800">
              <Bell className="h-3.5 w-3.5 text-blue-600" />
              System Administrator · Notification Center
            </span>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
              Bank Officer Notification Management
            </h1>
            <p className="text-sm text-slate-600">
              Publish policy alerts, lending notices, and targeted reminders directly to Bank
              Officers&apos; notification bells.
            </p>
          </div>
          <button
            type="button"
            onClick={loadData}
            className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-4 py-2 text-xs font-bold text-blue-700 hover:bg-sky-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        <MetricCard
          label="Total Notifications"
          value={notifications.length}
          tone="blue"
          icon={<Bell className="h-4 w-4" />}
        />
        <MetricCard
          label="Active Broadcasts"
          value={activeCount}
          tone="emerald"
        />
        <MetricCard
          label="Urgent Alerts"
          value={urgentCount}
          tone={urgentCount > 0 ? "rose" : "sky"}
        />
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          <ShieldAlert className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Create Notification Form */}
      <form
        onSubmit={handlePublish}
        className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4"
      >
        <div className="flex items-center gap-2 border-b border-sky-100 pb-3">
          <BellPlus className="h-5 w-5 text-blue-600" />
          <h2 className="text-base font-bold text-slate-900">Publish New Notification</h2>
        </div>

        <div className="grid gap-4 sm:grid-cols-3">
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">Title *</label>
            <input
              type="text"
              required
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="e.g. Q4 Credit Policy Update"
              className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Target Audience
            </label>
            <select
              value={targetOfficer}
              onChange={(e) => setTargetOfficer(e.target.value)}
              className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm"
            >
              <option value="ALL">All Bank Officers</option>
              {officerOptions.map((o) => (
                <option key={o.id} value={o.id}>
                  {o.id} — {o.name}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">Priority</label>
            <select
              value={priority}
              onChange={(e) => setPriority(e.target.value as any)}
              className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm"
            >
              <option value="info">Info</option>
              <option value="important">Important</option>
              <option value="urgent">Urgent</option>
            </select>
          </div>
        </div>

        <div>
          <label className="block text-xs font-semibold text-slate-700 mb-1">
            Message / Details *
          </label>
          <textarea
            rows={2}
            required
            value={detail}
            onChange={(e) => setDetail(e.target.value)}
            placeholder="Write the notice to display in officers' notification bells..."
            className="w-full rounded-xl border border-sky-200 bg-sky-50/30 px-3 py-2 text-sm"
          />
        </div>

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={submitting}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-5 py-2.5 text-sm font-bold text-white shadow-md hover:from-blue-800 hover:to-sky-600 disabled:opacity-60"
          >
            <Send className="h-4 w-4" />
            {submitting ? "Publishing..." : "Publish Notification"}
          </button>
        </div>
      </form>

      {/* Notifications Management Table */}
      <div className="rounded-3xl border border-sky-100 bg-white p-6 shadow-sm space-y-4">
        <h2 className="text-base font-bold text-slate-900">Published Notifications</h2>
        <div className="overflow-x-auto rounded-2xl border border-sky-100">
          <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
            <thead className="bg-sky-50/80 text-slate-700">
              <tr>
                <th className="px-4 py-3 font-bold">Title &amp; Message</th>
                <th className="px-4 py-3 font-bold">Target</th>
                <th className="px-4 py-3 font-bold">Priority</th>
                <th className="px-4 py-3 font-bold">Status</th>
                <th className="px-4 py-3 font-bold">Published</th>
                <th className="px-4 py-3 font-bold text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {notifications.map((n) => (
                <tr key={n.notification_id} className="hover:bg-sky-50/30">
                  <td className="px-4 py-3 max-w-md">
                    <div className="font-bold text-slate-900">{n.title}</div>
                    <div className="text-slate-600">{n.detail}</div>
                  </td>
                  <td className="px-4 py-3 font-semibold text-blue-700">
                    {n.target_officer_id || "All Officers"}
                  </td>
                  <td className="px-4 py-3">
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold uppercase ${
                        n.priority === "urgent"
                          ? "bg-rose-100 text-rose-800"
                          : n.priority === "important"
                          ? "bg-amber-100 text-amber-800"
                          : "bg-sky-100 text-sky-800"
                      }`}
                    >
                      {n.priority}
                    </span>
                  </td>
                  <td className="px-4 py-3">
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                        n.is_active
                          ? "bg-emerald-100 text-emerald-800"
                          : "bg-slate-100 text-slate-600"
                      }`}
                    >
                      {n.is_active ? "Active" : "Archived"}
                    </span>
                  </td>
                  <td className="px-4 py-3 text-slate-500">
                    {new Date(n.created_at).toLocaleDateString()}
                  </td>
                  <td className="px-4 py-3 text-right space-x-2 whitespace-nowrap">
                    <button
                      type="button"
                      onClick={() => handleToggleActive(n)}
                      className="rounded-lg border border-sky-200 bg-sky-50 px-2.5 py-1 text-[11px] font-semibold text-blue-700 hover:bg-sky-100"
                    >
                      {n.is_active ? "Archive" : "Activate"}
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDelete(n.notification_id)}
                      className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-2.5 py-1 text-[11px] font-bold text-white hover:bg-rose-700"
                    >
                      <Trash2 className="h-3 w-3" />
                      Delete
                    </button>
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

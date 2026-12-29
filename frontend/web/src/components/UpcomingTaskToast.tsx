import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { BellRing, Check, Clock, X } from "lucide-react";
import { useLoanCase } from "../context/LoanCaseContext";
import {
  FollowUpTask,
  loadFollowUpTasks,
  loadOfficerPreferences,
  saveFollowUpTasks,
} from "../utils/officerSettings";

function isNearDeadline(task: FollowUpTask): boolean {
  if (task.done) return false;
  if (task.priority === "High") return true;
  return /today|tomorrow|soon|hr|min|urgent|due/i.test(task.due);
}

export default function UpcomingTaskToast() {
  const navigate = useNavigate();
  const { selectCase } = useLoanCase();
  const [alerts, setAlerts] = useState<FollowUpTask[]>([]);
  const [dismissedIds, setDismissedIds] = useState<string[]>([]);

  const refreshAlerts = useCallback(() => {
    const prefs = loadOfficerPreferences();
    if (!prefs.pendingCaseReminders) {
      setAlerts([]);
      return;
    }
    const near = loadFollowUpTasks().filter(isNearDeadline);
    setAlerts(near);
  }, []);

  useEffect(() => {
    refreshAlerts();
    const onUpdated = () => refreshAlerts();
    window.addEventListener("finsight-tasks-updated", onUpdated);
    const interval = window.setInterval(refreshAlerts, 60_000);
    return () => {
      window.removeEventListener("finsight-tasks-updated", onUpdated);
      window.clearInterval(interval);
    };
  }, [refreshAlerts]);

  const visibleAlerts = alerts.filter((a) => !dismissedIds.includes(a.id));
  const current = visibleAlerts[0];

  if (!current) return null;

  function handleDismiss(id: string) {
    setDismissedIds((prev) => [...prev, id]);
  }

  function handleMarkDone(id: string) {
    const all = loadFollowUpTasks().map((t) =>
      t.id === id ? { ...t, done: true } : t
    );
    saveFollowUpTasks(all);
  }

  async function handleReview(ref: string, id: string) {
    await selectCase(ref);
    handleDismiss(id);
    navigate("/dashboard");
  }

  return (
    <div
      role="status"
      aria-live="polite"
      className="fixed bottom-5 right-5 z-50 w-[340px] max-w-[calc(100vw-2rem)] rounded-2xl border border-sky-200/90 bg-white/95 p-4 shadow-2xl backdrop-blur-md transition-all dark:border-sky-400/30 dark:bg-navy-900/95"
    >
      {/* Phone-style App Header */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="relative flex h-7 w-7 items-center justify-center rounded-xl bg-gradient-to-br from-blue-700 to-sky-500 text-white shadow-sm">
            <BellRing className="h-3.5 w-3.5" />
            <span className="absolute -right-0.5 -top-0.5 h-2.5 w-2.5 rounded-full bg-amber-400 ring-2 ring-white dark:ring-navy-900 animate-pulse" />
          </span>
          <div>
            <div className="text-[11px] font-bold text-slate-900 dark:text-white">
              FinSight AI · Deadline Alert
            </div>
            <div className="text-[10px] text-slate-500 dark:text-sky-300/80">
              {visibleAlerts.length > 1
                ? `${visibleAlerts.length} urgent tasks · now`
                : "Upcoming task due soon · now"}
            </div>
          </div>
        </div>

        <button
          type="button"
          onClick={() => handleDismiss(current.id)}
          aria-label="Dismiss notification"
          className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-100 hover:text-slate-700 dark:hover:bg-navy-800"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Notification Body */}
      <div className="mt-3 rounded-xl border border-amber-200/80 bg-amber-50/70 p-3 dark:border-amber-400/25 dark:bg-amber-950/30">
        <div className="flex items-center justify-between gap-2">
          <span className="font-mono text-[11px] font-bold text-blue-800 dark:text-sky-300">
            {current.ref}
          </span>
          <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-bold text-amber-800 dark:bg-amber-900/60 dark:text-amber-200">
            <Clock className="h-2.5 w-2.5" />
            {current.due}
          </span>
        </div>
        <p className="mt-1.5 text-xs font-semibold text-slate-800 dark:text-slate-100">
          {current.task}
        </p>
      </div>

      {/* Quick Actions */}
      <div className="mt-3 flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => handleMarkDone(current.id)}
          className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white px-3 py-1.5 text-[11px] font-semibold text-slate-700 transition hover:bg-sky-50 dark:border-sky-400/25 dark:bg-navy-800 dark:text-slate-200"
        >
          <Check className="h-3.5 w-3.5 text-emerald-600" />
          Mark Done
        </button>
        <button
          type="button"
          onClick={() => handleReview(current.ref, current.id)}
          className="inline-flex items-center gap-1 rounded-xl bg-blue-700 px-3.5 py-1.5 text-[11px] font-semibold text-white shadow-sm transition hover:bg-blue-800"
        >
          Review Case
        </button>
      </div>
    </div>
  );
}

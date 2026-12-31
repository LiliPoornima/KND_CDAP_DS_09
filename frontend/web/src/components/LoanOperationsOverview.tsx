import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  ArrowRight,
  BarChart3,
  CalendarClock,
  CheckCircle2,
  Clock,
  Plus,
} from "lucide-react";
import { LoanCaseListItem } from "../context/LoanCaseContext";
import {
  FollowUpTask,
  formatCurrencyAmount,
  formatOfficerDate,
  getSlaDaysPending,
  loadFollowUpTasks,
  OfficerPreferences,
  saveFollowUpTasks,
} from "../utils/officerSettings";

interface LoanOperationsOverviewProps {
  casesList: LoanCaseListItem[];
  activeReference: string;
  prefs: OfficerPreferences;
  onSelectCase: (ref: string) => void;
}

export default function LoanOperationsOverview({
  casesList,
  activeReference,
  prefs,
  onSelectCase,
}: LoanOperationsOverviewProps) {
  const [tasks, setTasks] = useState<FollowUpTask[]>(() => loadFollowUpTasks());
  const [taskAlertDismissed, setTaskAlertDismissed] = useState(false);
  const [showAddTask, setShowAddTask] = useState(false);
  const [newTaskRef, setNewTaskRef] = useState(activeReference);
  const [newTaskText, setNewTaskText] = useState("");
  const [newTaskDue, setNewTaskDue] = useState("Tomorrow · 10:00 AM");
  const [newTaskPriority, setNewTaskPriority] = useState<"High" | "Normal">("Normal");
  const [recentTab, setRecentTab] = useState<"all" | "attention">("all");

  // Only upcoming & overdue follow-up tasks (exclude completed tasks)
  const activeTasks = useMemo(() => tasks.filter((t) => !t.done), [tasks]);

  // Real database monthly trends only (no hardcoded sample chart)
  const monthlyTrends = useMemo(() => {
    if (casesList.length === 0) return [];
    const now = new Date();
    const buckets: { key: string; month: string; total: number; approved: number }[] = [];
    for (let i = 5; i >= 0; i--) {
      const d = new Date(now.getFullYear(), now.getMonth() - i, 1);
      buckets.push({
        key: `${d.getFullYear()}-${d.getMonth()}`,
        month: d.toLocaleString("en-US", { month: "short" }),
        total: 0,
        approved: 0,
      });
    }
    casesList.forEach((c) => {
      const d = new Date(c.updated_at);
      if (Number.isNaN(d.getTime())) return;
      const key = `${d.getFullYear()}-${d.getMonth()}`;
      const bucket = buckets.find((b) => b.key === key);
      if (bucket) {
        bucket.total += 1;
        if (c.status === "Approved" || c.status === "Restructured") {
          bucket.approved += 1;
        }
      }
    });
    return buckets;
  }, [casesList]);

  const maxMonthlyTotal = Math.max(...monthlyTrends.map((m) => m.total), 1);

  const needsAttention = (c: LoanCaseListItem) =>
    c.status === "Pending" ||
    c.status === "In Review" ||
    !c.assessments?.CR_01 ||
    /high/i.test(c.assessments?.CR_01?.summary_label || "");

  const displayedCases = useMemo(() => {
    const base = recentTab === "attention" ? casesList.filter(needsAttention) : casesList;
    return base.slice(0, 5);
  }, [casesList, recentTab]);

  const attentionCount = useMemo(
    () => casesList.filter(needsAttention).length,
    [casesList]
  );

  function markTaskDone(id: string) {
    setTasks((prev) => {
      const next = prev.map((t) => (t.id === id ? { ...t, done: true } : t));
      saveFollowUpTasks(next);
      return next;
    });
  }

  function handleAddTask(e: React.FormEvent) {
    e.preventDefault();
    if (!newTaskText.trim()) return;
    const created: FollowUpTask = {
      id: `TSK-${Date.now().toString().slice(-4)}`,
      ref: newTaskRef.trim() || activeReference,
      task: newTaskText.trim(),
      due: newTaskDue.trim() || "Upcoming",
      priority: newTaskPriority,
      done: false,
    };
    setTasks((prev) => {
      const next = [created, ...prev];
      saveFollowUpTasks(next);
      return next;
    });
    setNewTaskText("");
    setShowAddTask(false);
  }

  return (
    <div className="space-y-6">
      {/* Row 1: Real Database Monthly Trends + Officer Schedule (Upcoming & Overdue Only) */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Monthly Loan Application Trends */}
        <section className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm lg:col-span-7 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
                <BarChart3 className="h-3.5 w-3.5" />
                Database Analytics
              </span>
              <h3 className="mt-2 text-lg font-bold text-slate-900">
                Monthly Loan Application Trends
              </h3>
              <p className="text-xs text-slate-500">
                6-month volume of submitted vs. approved applications from PostgreSQL.
              </p>
            </div>
            {monthlyTrends.length > 0 && (
              <div className="flex items-center gap-4 text-xs font-semibold text-slate-600">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-sky-300" />
                  Total
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-blue-700" />
                  Approved
                </span>
              </div>
            )}
          </div>

          {monthlyTrends.length === 0 ? (
            <div className="flex h-40 flex-col items-center justify-center rounded-xl border border-dashed border-sky-200 bg-sky-50/40 px-4 text-center text-xs text-slate-500">
              <BarChart3 className="mb-2 h-6 w-6 text-sky-400" />
              <p className="font-semibold text-slate-700">
                No database application records available yet.
              </p>
              <p className="mt-1">
                Monthly trends will populate automatically once loan applications are saved in PostgreSQL.
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-6 gap-3 pt-2">
              {monthlyTrends.map((item) => {
                const totalHeight =
                  item.total > 0 ? Math.max(10, Math.round((item.total / maxMonthlyTotal) * 112)) : 4;
                const approvedHeight =
                  item.approved > 0
                    ? Math.max(8, Math.round((item.approved / maxMonthlyTotal) * 112))
                    : 0;
                return (
                  <div key={item.month} className="flex flex-col items-center gap-2">
                    <div className="text-[11px] font-bold text-slate-700">
                      {item.total}
                      <span className="font-normal text-slate-400">/{item.approved}</span>
                    </div>
                    <div className="flex h-32 w-full items-end justify-center gap-1.5 rounded-xl bg-slate-50/80 px-2 py-2">
                      <div
                        title={`${item.month} Total: ${item.total}`}
                        style={{ height: `${totalHeight}px` }}
                        className="w-4 rounded-t-md bg-sky-300 transition-all"
                      />
                      <div
                        title={`${item.month} Approved: ${item.approved}`}
                        style={{ height: `${approvedHeight}px` }}
                        className="w-4 rounded-t-md bg-blue-700 transition-all"
                      />
                    </div>
                    <span className="text-xs font-semibold text-slate-600">{item.month}</span>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Officer Schedule: Upcoming Tasks & Overdue Follow-ups Only */}
        <section className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm lg:col-span-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
                <CalendarClock className="h-3.5 w-3.5" />
                Officer Schedule
              </span>
              <h3 className="mt-2 text-lg font-bold text-slate-900">
                Upcoming &amp; Overdue Follow-ups
              </h3>
            </div>
            <button
              type="button"
              onClick={() => setShowAddTask((v) => !v)}
              className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-sky-50 px-3 py-1.5 text-xs font-semibold text-blue-800 transition hover:bg-sky-100"
            >
              <Plus className="h-3.5 w-3.5" />
              Add Task
            </button>
          </div>

          {!taskAlertDismissed && activeTasks.length > 0 && (
            <div className="flex items-center justify-between gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900">
              <div className="flex items-center gap-2">
                <AlertCircle className="h-4 w-4 shrink-0 text-amber-600" />
                <span>
                  <strong>Task Alert:</strong> {activeTasks.length} upcoming{" "}
                  {activeTasks.length === 1 ? "task" : "tasks"} (
                  {activeTasks.filter((t) => t.priority === "High").length} high priority) due.
                </span>
              </div>
              <button
                type="button"
                onClick={() => setTaskAlertDismissed(true)}
                className="shrink-0 text-[11px] font-bold text-amber-800 hover:underline"
              >
                Dismiss
              </button>
            </div>
          )}

          {showAddTask && (
            <form
              onSubmit={handleAddTask}
              className="rounded-xl border border-sky-200 bg-sky-50/60 p-3 space-y-2 text-xs"
            >
              <div className="grid grid-cols-2 gap-2">
                <input
                  type="text"
                  value={newTaskRef}
                  onChange={(e) => setNewTaskRef(e.target.value)}
                  placeholder="Case Ref (e.g. APP-2026-0418)"
                  className="rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 text-xs text-slate-900"
                />
                <select
                  value={newTaskPriority}
                  onChange={(e) => setNewTaskPriority(e.target.value as "High" | "Normal")}
                  className="rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 text-xs text-slate-900"
                >
                  <option value="High">High Priority</option>
                  <option value="Normal">Normal Priority</option>
                </select>
              </div>
              <input
                type="text"
                required
                value={newTaskText}
                onChange={(e) => setNewTaskText(e.target.value)}
                placeholder="Follow-up action (e.g. Verify salary slip)"
                className="w-full rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 text-xs text-slate-900"
              />
              <div className="flex items-center justify-between gap-2">
                <input
                  type="text"
                  value={newTaskDue}
                  onChange={(e) => setNewTaskDue(e.target.value)}
                  placeholder="Due time"
                  className="flex-1 rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 text-xs text-slate-900"
                />
                <button
                  type="submit"
                  className="rounded-lg bg-blue-700 px-3 py-1.5 font-semibold text-white hover:bg-blue-800"
                >
                  Save
                </button>
              </div>
            </form>
          )}

          {activeTasks.length === 0 ? (
            <div className="rounded-xl border border-dashed border-sky-200 bg-sky-50/40 p-6 text-center text-xs text-slate-500">
              All scheduled follow-up tasks are completed.
            </div>
          ) : (
            <div className="space-y-2.5 max-h-64 overflow-y-auto pr-1">
              {activeTasks.map((item) => {
                const isOverdue = /overdue|today/i.test(item.due);
                return (
                  <div
                    key={item.id}
                    className="flex items-start justify-between gap-3 rounded-xl border border-sky-100 bg-sky-50/40 p-3.5"
                  >
                    <div className="flex items-start gap-2.5">
                      <input
                        type="checkbox"
                        checked={false}
                        onChange={() => markTaskDone(item.id)}
                        title="Mark task complete"
                        className="mt-1 h-4 w-4 rounded border-sky-300 text-blue-700 focus:ring-blue-600"
                      />
                      <div className="space-y-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-mono text-[11px] font-bold text-blue-800">
                            {item.ref}
                          </span>
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                              item.priority === "High"
                                ? "bg-amber-100 text-amber-800"
                                : "bg-sky-100 text-blue-800"
                            }`}
                          >
                            {item.priority}
                          </span>
                          {isOverdue && (
                            <span className="rounded-full bg-rose-100 px-2 py-0.5 text-[10px] font-bold text-rose-700">
                              Due / Overdue
                            </span>
                          )}
                        </div>
                        <div className="text-xs font-semibold text-slate-800">{item.task}</div>
                        <div className="inline-flex items-center gap-1 text-[11px] text-slate-500">
                          <Clock className="h-3 w-3" />
                          {item.due}
                        </div>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => onSelectCase(item.ref)}
                      className="shrink-0 rounded-lg border border-sky-200 bg-white px-2.5 py-1 text-[11px] font-bold text-blue-700 hover:bg-sky-50"
                    >
                      Open
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>

      {/* Row 2: Unified Recent Applications & Requiring Attention (Single Linked Source) */}
      <section className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Linked Case Activity
            </span>
            <h3 className="mt-2 text-lg font-bold text-slate-900">
              Recent Applications
            </h3>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setRecentTab("all")}
              className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
                recentTab === "all"
                  ? "bg-blue-700 text-white"
                  : "border border-sky-200 bg-white text-slate-700 hover:bg-sky-50"
              }`}
            >
              All Recent ({casesList.length})
            </button>
            <button
              type="button"
              onClick={() => setRecentTab("attention")}
              className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
                recentTab === "attention"
                  ? "bg-amber-600 text-white"
                  : "border border-amber-200 bg-amber-50 text-amber-800 hover:bg-amber-100"
              }`}
            >
              Requiring Attention ({attentionCount})
            </button>
            <Link
              to="/applicant-assessment?flow=assessment"
              className="inline-flex items-center gap-1 text-xs font-bold text-blue-700 hover:underline ml-2"
            >
              New Loan Application
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>

        {displayedCases.length === 0 ? (
          <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-4 flex items-center justify-between gap-3 text-xs">
            <div>
              <div className="font-bold text-slate-900">
                {casesList.length === 0
                  ? `Active Draft (${activeReference})`
                  : "No applications currently require priority attention."}
              </div>
              <div className="text-slate-500">
                {casesList.length === 0
                  ? "No saved PostgreSQL applications yet. Start screening to record this case."
                  : "Switch to All Recent to inspect all saved applications."}
              </div>
            </div>
            <Link
              to="/applicant-assessment?flow=assessment"
              className="rounded-lg bg-blue-700 px-3 py-1.5 font-bold text-white hover:bg-blue-800"
            >
              Screen Now
            </Link>
          </div>
        ) : (
          <div className="divide-y divide-sky-100 rounded-xl border border-sky-100">
            {displayedCases.map((c) => {
              const sla = getSlaDaysPending(c.updated_at);
              const missingSteps = [
                !c.assessments?.CR_01 ? "Credit Risk" : null,
                !c.assessments?.FI_02 ? "Inclusion" : null,
                !c.assessments?.FC_04 ? "Well-being" : null,
              ].filter(Boolean);
              const isAttention = needsAttention(c);
              return (
                <div
                  key={c.case_id}
                  className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-xs"
                >
                  <div>
                    <div className="flex flex-wrap items-center gap-2 font-bold text-slate-900">
                      <span>
                        {c.applicant_reference}
                        {c.applicant_name ? ` · ${c.applicant_name}` : ""}
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                          sla.tone === "urgent"
                            ? "bg-rose-100 text-rose-700"
                            : sla.tone === "warn"
                            ? "bg-amber-100 text-amber-800"
                            : "bg-slate-100 text-slate-600"
                        }`}
                      >
                        {sla.label}
                      </span>
                      {isAttention && (
                        <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-bold text-amber-800">
                          {missingSteps.length > 0
                            ? `Pending: ${missingSteps.join(", ")}`
                            : "Needs Review"}
                        </span>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-500">
                      Requested: {formatCurrencyAmount(c.requested_amount, prefs.currencyFormat)} ·
                      Updated {formatOfficerDate(c.updated_at, prefs.dateFormat)}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="rounded-full bg-sky-100 px-2.5 py-0.5 text-[11px] font-bold text-blue-800">
                      {c.status}
                    </span>
                    <button
                      type="button"
                      onClick={() => onSelectCase(c.applicant_reference)}
                      className="rounded-lg border border-sky-200 bg-white px-2.5 py-1 font-bold text-blue-700 hover:bg-sky-50"
                    >
                      {c.applicant_reference === activeReference ? "Active" : "Load Case"}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}

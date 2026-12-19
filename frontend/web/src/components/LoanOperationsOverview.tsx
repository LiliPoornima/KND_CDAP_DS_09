import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  ArrowRight,
  BarChart3,
  CalendarClock,
  CheckCircle2,
  Clock,
  FileWarning,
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

const SAMPLE_MONTHLY_TRENDS = [
  { month: "Jul", total: 18, approved: 11 },
  { month: "Aug", total: 22, approved: 14 },
  { month: "Sep", total: 19, approved: 12 },
  { month: "Oct", total: 27, approved: 18 },
  { month: "Nov", total: 31, approved: 21 },
  { month: "Dec", total: 24, approved: 16 },
];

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
  const [showAddTask, setShowAddTask] = useState(false);
  const [newTaskRef, setNewTaskRef] = useState(activeReference);
  const [newTaskText, setNewTaskText] = useState("");
  const [newTaskDue, setNewTaskDue] = useState("Tomorrow · 10:00 AM");
  const [newTaskPriority, setNewTaskPriority] = useState<"High" | "Normal">("Normal");

  const monthlyTrends = useMemo(() => {
    if (casesList.length < 3) {
      return { data: SAMPLE_MONTHLY_TRENDS, isLive: false };
    }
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
    return { data: buckets, isLive: true };
  }, [casesList]);

  const maxMonthlyTotal = Math.max(...monthlyTrends.data.map((m) => m.total), 1);

  const attentionCases = casesList.filter(
    (c) =>
      c.status === "Pending" ||
      c.status === "In Review" ||
      !c.assessments?.CR_01 ||
      /high/i.test(c.assessments?.CR_01?.summary_label || "")
  );

  const recentCases = casesList.slice(0, 4);

  function toggleTaskDone(id: string) {
    setTasks((prev) => {
      const next = prev.map((t) => (t.id === id ? { ...t, done: !t.done } : t));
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
      {/* Row 1: Monthly Trends + Upcoming Follow-up Tasks */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Monthly Loan Application Trends */}
        <section className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm lg:col-span-7 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
                <BarChart3 className="h-3.5 w-3.5" />
                {monthlyTrends.isLive ? "Live Portfolio Analytics" : "Portfolio Analytics (Sample)"}
              </span>
              <h3 className="mt-2 text-lg font-bold text-slate-900">
                Monthly Loan Application Trends
              </h3>
              <p className="text-xs text-slate-500">
                6-month volume of total submitted applications vs. approved facilities.
              </p>
            </div>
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
          </div>

          <div className="grid grid-cols-6 gap-3 pt-2">
            {monthlyTrends.data.map((item) => {
              const totalHeight = item.total > 0 ? Math.max(10, Math.round((item.total / maxMonthlyTotal) * 112)) : 4;
              const approvedHeight =
                item.approved > 0 ? Math.max(8, Math.round((item.approved / maxMonthlyTotal) * 112)) : 0;
              return (
                <div key={item.month} className="flex flex-col items-center gap-2">
                  <div className="text-[11px] font-bold text-slate-700">
                    {item.total}
                    <span className="text-slate-400 font-normal">/{item.approved}</span>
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
        </section>

        {/* Upcoming Follow-up Tasks */}
        <section className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm lg:col-span-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
                <CalendarClock className="h-3.5 w-3.5" />
                Officer Schedule
              </span>
              <h3 className="mt-2 text-lg font-bold text-slate-900">
                Upcoming Follow-up Tasks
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

          <div className="space-y-2.5 max-h-64 overflow-y-auto pr-1">
            {tasks.map((item) => (
              <div
                key={item.id}
                className={`flex items-start justify-between gap-3 rounded-xl border p-3.5 transition ${
                  item.done
                    ? "border-slate-200 bg-slate-50 opacity-70"
                    : "border-sky-100 bg-sky-50/40"
                }`}
              >
                <div className="flex items-start gap-2.5">
                  <input
                    type="checkbox"
                    checked={item.done}
                    onChange={() => toggleTaskDone(item.id)}
                    className="mt-1 h-4 w-4 rounded border-sky-300 text-blue-700 focus:ring-blue-600"
                  />
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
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
                    </div>
                    <div
                      className={`text-xs font-semibold ${
                        item.done ? "line-through text-slate-500" : "text-slate-800"
                      }`}
                    >
                      {item.task}
                    </div>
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
            ))}
          </div>
        </section>
      </div>

      {/* Row 2: Applications Requiring Attention + Recent Applications */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Applications Requiring Attention */}
        <section className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm lg:col-span-5 space-y-4">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-amber-800">
              <AlertCircle className="h-3.5 w-3.5" />
              Action Needed
            </span>
            <h3 className="mt-2 text-lg font-bold text-slate-900">
              Applications Requiring Attention
            </h3>
          </div>

          {attentionCases.length === 0 ? (
            <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-4 text-xs text-slate-600 space-y-2">
              <div className="flex items-center gap-2 font-semibold text-slate-800">
                <FileWarning className="h-4 w-4 text-amber-600" />
                Active Case ({activeReference})
              </div>
              <p>
                Complete Step 1 Credit Risk screening and supporting checks to clear this case for final underwriting.
              </p>
            </div>
          ) : (
            <div className="space-y-2.5">
              {attentionCases.slice(0, 4).map((c) => {
                const missingSteps = [
                  !c.assessments?.CR_01 ? "Credit Risk" : null,
                  !c.assessments?.FI_02 ? "Inclusion" : null,
                  !c.assessments?.FC_04 ? "Well-being" : null,
                ].filter(Boolean);
                const sla = getSlaDaysPending(c.updated_at);
                return (
                  <div
                    key={c.case_id}
                    className="flex items-center justify-between gap-3 rounded-xl border border-amber-200/80 bg-amber-50/40 p-3.5"
                  >
                    <div>
                      <div className="flex items-center gap-2 text-xs font-bold text-slate-900">
                        <span>{c.applicant_reference}</span>
                        <span
                          className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                            sla.tone === "urgent"
                              ? "bg-rose-100 text-rose-700"
                              : sla.tone === "warn"
                              ? "bg-amber-100 text-amber-800"
                              : "bg-sky-100 text-blue-800"
                          }`}
                        >
                          {sla.label}
                        </span>
                      </div>
                      <div className="text-[11px] text-amber-800">
                        {missingSteps.length > 0
                          ? `Waiting on: ${missingSteps.join(", ")}`
                          : `Flagged: ${c.assessments?.CR_01?.summary_label || "Review required"}`}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => onSelectCase(c.applicant_reference)}
                      className="rounded-lg bg-blue-700 px-3 py-1.5 text-[11px] font-bold text-white hover:bg-blue-800"
                    >
                      Review
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Recent Applications */}
        <section className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm lg:col-span-7 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
                <CheckCircle2 className="h-3.5 w-3.5" />
                Latest Activity
              </span>
              <h3 className="mt-2 text-lg font-bold text-slate-900">
                Recent Applications
              </h3>
            </div>
            <Link
              to="/applicant-assessment?flow=assessment"
              className="inline-flex items-center gap-1.5 text-xs font-bold text-blue-700 hover:underline"
            >
              New Loan Application
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          {recentCases.length === 0 ? (
            <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-4 flex items-center justify-between gap-3 text-xs">
              <div>
                <div className="font-bold text-slate-900">{activeReference}</div>
                <div className="text-slate-500">Active draft application · Pending screening</div>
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
              {recentCases.map((c) => {
                const sla = getSlaDaysPending(c.updated_at);
                return (
                  <div
                    key={c.case_id}
                    className="flex items-center justify-between gap-3 px-4 py-3 text-xs"
                  >
                    <div>
                      <div className="flex items-center gap-2 font-bold text-slate-900">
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
                        Open
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

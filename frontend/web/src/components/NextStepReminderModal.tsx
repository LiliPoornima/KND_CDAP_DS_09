import { useNavigate } from "react-router-dom";
import { ArrowRight, CheckCircle2, Sparkles, X } from "lucide-react";

interface NextStepReminderModalProps {
  open: boolean;
  onClose: () => void;
  title: string;
  description: string;
  upcomingSteps: { label: string; title: string; note: string }[];
  primaryLabel: string;
  primaryTo: string;
}

/** Prompt shown after completing an assessment step to guide the officer to remaining steps. */
export default function NextStepReminderModal({
  open,
  onClose,
  title,
  description,
  upcomingSteps,
  primaryLabel,
  primaryTo,
}: NextStepReminderModalProps) {
  const navigate = useNavigate();

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-sm">
      <div className="dark-popover w-full max-w-md rounded-3xl border border-sky-200 bg-white p-6 shadow-2xl space-y-4">
        <div className="flex items-start justify-between gap-3 border-b border-sky-100 pb-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-emerald-500 text-white shadow-sm">
              <CheckCircle2 className="h-5 w-5" />
            </div>
            <div>
              <span className="text-[11px] font-bold uppercase tracking-wider text-emerald-600">
                Step Completed
              </span>
              <h3 className="text-base font-bold text-slate-900">{title}</h3>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close reminder"
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <p className="text-xs leading-relaxed text-slate-600">{description}</p>

        <div className="space-y-2">
          {upcomingSteps.map((s) => (
            <div
              key={s.label}
              className="flex items-start gap-2.5 rounded-2xl border border-sky-100 bg-sky-50/70 px-3.5 py-2.5 text-xs"
            >
              <Sparkles className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
              <div>
                <div className="font-bold text-slate-900">
                  {s.label}: {s.title}
                </div>
                <div className="text-[11px] text-slate-600">{s.note}</div>
              </div>
            </div>
          ))}
        </div>

        <div className="flex flex-col-reverse gap-2 pt-1 sm:flex-row sm:justify-end">
          <button
            type="button"
            onClick={onClose}
            className="rounded-xl border border-sky-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-sky-50"
          >
            Stay &amp; Review Results
          </button>
          <button
            type="button"
            onClick={() => {
              onClose();
              navigate(primaryTo);
            }}
            className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-4 py-2 text-xs font-bold text-white shadow-sm hover:from-blue-800 hover:to-sky-600"
          >
            {primaryLabel}
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}

import { ReactNode } from "react";

interface MetricCardProps {
  label: string;
  value: string | number;
  subtext?: string;
  tone?: "blue" | "sky" | "emerald" | "amber" | "rose";
  icon?: ReactNode;
}

const TONE_MAP = {
  blue: "border-blue-200/80 from-white to-blue-50/70 text-blue-700",
  sky: "border-sky-200/80 from-white to-sky-50/80 text-sky-700",
  emerald: "border-emerald-200/80 from-white to-emerald-50/70 text-emerald-700",
  amber: "border-amber-200/80 from-white to-amber-50/70 text-amber-700",
  rose: "border-rose-200/80 from-white to-rose-50/70 text-rose-700",
};

export default function MetricCard({
  label,
  value,
  subtext,
  tone = "blue",
  icon,
}: MetricCardProps) {
  return (
    <div
      className={`rounded-2xl border bg-gradient-to-br p-4 shadow-sm transition hover:shadow-md ${TONE_MAP[tone]}`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
          {label}
        </span>
        {icon && <span className="text-sky-600">{icon}</span>}
      </div>
      <div className="mt-2 text-2xl font-bold tracking-tight text-slate-900">{value}</div>
      {subtext && <p className="mt-1 text-xs text-slate-600">{subtext}</p>}
    </div>
  );
}

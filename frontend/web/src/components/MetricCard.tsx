import { ReactNode } from "react";

interface MetricCardProps {
  label: string;
  value: string | number;
  subtext?: string;
  tone?: "blue" | "sky" | "emerald" | "amber" | "rose";
  icon?: ReactNode;
  onClick?: () => void;
}

const TONE_MAP = {
  blue: "border-blue-200/80 from-white to-blue-50/70 text-blue-700 dark:border-sky-400/20 dark:from-navy-900 dark:to-navy-800 dark:text-sky-300",
  sky: "border-sky-200/80 from-white to-sky-50/80 text-sky-700 dark:border-sky-400/20 dark:from-navy-900 dark:to-blue-950/70 dark:text-sky-300",
  emerald: "border-emerald-200/80 from-white to-emerald-50/70 text-emerald-700 dark:border-emerald-500/30 dark:from-navy-900 dark:to-emerald-950/30 dark:text-emerald-300",
  amber: "border-amber-200/80 from-white to-amber-50/70 text-amber-700 dark:border-amber-500/30 dark:from-navy-900 dark:to-amber-950/30 dark:text-amber-300",
  rose: "border-rose-200/80 from-white to-rose-50/70 text-rose-700 dark:border-rose-500/30 dark:from-navy-900 dark:to-rose-950/30 dark:text-rose-300",
};

export default function MetricCard({
  label,
  value,
  subtext,
  tone = "blue",
  icon,
  onClick,
}: MetricCardProps) {
  return (
    <div
      onClick={onClick}
      role={onClick ? "button" : undefined}
      tabIndex={onClick ? 0 : undefined}
      onKeyDown={
        onClick
          ? (e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                onClick();
              }
            }
          : undefined
      }
      className={`metric-card rounded-2xl border bg-gradient-to-br p-4 shadow-sm transition hover:shadow-md ${
        onClick ? "cursor-pointer" : ""
      } ${TONE_MAP[tone]}`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
          {label}
        </span>
        {icon && <span className="text-sky-600 dark:text-sky-400">{icon}</span>}
      </div>
      <div className="mt-2 text-2xl font-bold tracking-tight text-slate-900 dark:text-white">{value}</div>
      {subtext && <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">{subtext}</p>}
    </div>
  );
}

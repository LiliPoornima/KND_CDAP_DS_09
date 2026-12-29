import { ReactNode } from "react";

interface MetricCardProps {
  label: string;
  value: string | number;
  subtext?: string;
  tone?: "blue" | "sky" | "emerald" | "amber" | "rose" | "indigo";
  variant?: "default" | "banking";
  icon?: ReactNode;
  onClick?: () => void;
}

const TONE_MAP = {
  blue: "border-blue-200/80 from-white to-blue-50/70 text-blue-700 dark:border-sky-400/20 dark:from-navy-900 dark:to-navy-800 dark:text-sky-300",
  sky: "border-sky-200/80 from-white to-sky-50/80 text-sky-700 dark:border-sky-400/20 dark:from-navy-900 dark:to-blue-950/70 dark:text-sky-300",
  emerald: "border-emerald-200/80 from-white to-emerald-50/70 text-emerald-700 dark:border-emerald-500/30 dark:from-navy-900 dark:to-emerald-950/30 dark:text-emerald-300",
  amber: "border-amber-200/80 from-white to-amber-50/70 text-amber-700 dark:border-amber-500/30 dark:from-navy-900 dark:to-amber-950/30 dark:text-amber-300",
  rose: "border-rose-200/80 from-white to-rose-50/70 text-rose-700 dark:border-rose-500/30 dark:from-navy-900 dark:to-rose-950/30 dark:text-rose-300",
  indigo: "border-indigo-200/80 from-white to-indigo-50/70 text-indigo-700 dark:border-indigo-400/25 dark:from-navy-900 dark:to-indigo-950/40 dark:text-indigo-300",
};

const BANKING_TONE_MAP = {
  blue: {
    card: "border-blue-200/75 bg-blue-50/75 dark:border-sky-400/20 dark:bg-navy-900",
    accent: "text-blue-700 dark:text-sky-300",
  },
  sky: {
    card: "border-sky-200/80 bg-sky-50/85 dark:border-sky-400/20 dark:bg-navy-900",
    accent: "text-blue-700 dark:text-sky-300",
  },
  emerald: {
    card: "border-emerald-200/75 bg-emerald-50/75 dark:border-emerald-500/30 dark:bg-navy-900",
    accent: "text-emerald-700 dark:text-emerald-300",
  },
  amber: {
    card: "border-amber-200/75 bg-amber-50/75 dark:border-amber-500/30 dark:bg-navy-900",
    accent: "text-amber-800 dark:text-amber-300",
  },
  rose: {
    card: "border-rose-200/75 bg-rose-50/75 dark:border-rose-500/30 dark:bg-navy-900",
    accent: "text-rose-700 dark:text-rose-300",
  },
  indigo: {
    card: "border-indigo-200/75 bg-indigo-50/75 dark:border-indigo-400/25 dark:bg-navy-900",
    accent: "text-indigo-700 dark:text-indigo-300",
  },
};

export default function MetricCard({
  label,
  value,
  subtext,
  tone = "blue",
  variant = "default",
  icon,
  onClick,
}: MetricCardProps) {
  const interactiveProps = onClick
    ? {
        onClick,
        role: "button" as const,
        tabIndex: 0,
        onKeyDown: (e: React.KeyboardEvent<HTMLDivElement>) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onClick();
          }
        },
      }
    : {};

  if (variant === "banking") {
    const palette = BANKING_TONE_MAP[tone];
    return (
      <div
        {...interactiveProps}
        className={`metric-card rounded-2xl border px-5 py-4 transition hover:shadow-sm ${
          onClick ? "cursor-pointer" : ""
        } ${palette.card}`}
      >
        <div className={`text-xs font-semibold ${palette.accent}`}>{label}</div>
        <div className="mt-2 text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
          {value}
        </div>
        {subtext && <p className={`mt-2 text-xs font-medium ${palette.accent}`}>{subtext}</p>}
      </div>
    );
  }

  return (
    <div
      {...interactiveProps}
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

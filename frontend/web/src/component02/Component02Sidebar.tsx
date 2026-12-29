import { NavLink, Link } from "react-router-dom";
import { Activity, AlertTriangle, ArrowLeft, BarChart3, ClipboardList, Lightbulb, ShieldCheck, UserRound } from "lucide-react";

export const component02Items = [
  ["assessment", "Customer Assessment", ClipboardList],
  ["overview", "Financial Inclusion Overview", BarChart3],
  ["dimensions", "Five-Dimension Insights", Activity],
  ["profile", "Customer Inclusion Profile", UserRound],
  ["gaps", "Inclusion Gaps", AlertTriangle],
  ["explanations", "SHAP Explanations", ShieldCheck],
  ["recommendations", "Recommendations", Lightbulb],
] as const;

export default function Component02Sidebar({ caseId, caseLabel, onNavigate }: { caseId: string; caseLabel: string; onNavigate?: () => void }) {
  return <div className="flex h-full flex-col bg-gradient-to-b from-navy-950 via-navy-900 to-blue-900 p-4 text-white">
    <Link to="/dashboard" className="flex items-center gap-3 rounded-xl px-2 py-2" aria-label="Back to FinSight dashboard"><span className="grid h-10 w-10 place-items-center rounded-xl bg-gradient-to-br from-sky-400 to-blue-500 text-navy-950"><Activity size={20} /></span><span><span className="block text-sm font-extrabold">FinSight <b className="text-sky-300">AI</b></span><span className="text-[11px] text-sky-200">Component 02 workspace</span></span></Link>
    <div className="mt-5 rounded-2xl border border-sky-300/20 bg-white/10 p-3"><div className="text-[10px] font-bold uppercase tracking-widest text-sky-300">Assessment workflow</div><div className="mt-2 flex items-center gap-2 text-xs text-sky-100"><span className="grid h-6 w-6 place-items-center rounded-full border border-sky-200/50">1</span>Component 01</div><div className="mt-2 flex items-center gap-2 text-xs font-bold text-white"><span className="grid h-6 w-6 place-items-center rounded-full bg-sky-400 text-navy-950">2</span>Component 02</div></div>
    <div className="mt-5 rounded-2xl border border-sky-300/20 bg-white/10 p-3"><div className="text-[10px] font-bold uppercase tracking-widest text-sky-300">Selected case</div><div className="mt-1 truncate text-sm font-semibold">{caseLabel}</div><div className="mt-1 text-[11px] text-sky-200">Case-specific access is checked by the API.</div></div>
    <nav aria-label="Component 02 navigation" className="mt-5 space-y-1">{component02Items.map(([slug, label, Icon]) => <NavLink key={slug} to={`/assessments/${caseId}/component-02/${slug}`} onClick={onNavigate} className={({ isActive }) => `flex items-center gap-3 rounded-xl px-3 py-2.5 text-xs font-semibold transition ${isActive ? "bg-gradient-to-r from-sky-400 to-blue-500 text-navy-950 shadow-md" : "text-sky-100 hover:bg-white/10 hover:text-white"}`}><Icon size={16} /><span>{label}</span></NavLink>)}</nav>
    <div className="mt-auto border-t border-sky-200/15 pt-4"><Link to="/dashboard" className="flex items-center gap-2 rounded-lg px-3 py-2 text-xs text-sky-200 hover:bg-white/10"><ArrowLeft size={15} />FinSight main workspace</Link></div>
  </div>;
}

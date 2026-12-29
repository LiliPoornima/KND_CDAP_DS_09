import { ArrowLeft, ArrowRight, Menu } from "lucide-react";
import { Link } from "react-router-dom";

export default function Component02Header({ title, caseLabel, onOpenSidebar }: { title: string; caseLabel: string; onOpenSidebar: () => void }) {
  return <header className="navbar-glass sticky top-0 z-20 flex items-center justify-between border-b px-4 py-3 sm:px-6 lg:px-8">
    <div className="flex items-center gap-3"><button className="rounded-lg border border-sky-200 p-2 text-blue-700 lg:hidden" onClick={onOpenSidebar} aria-label="Open Component 02 navigation"><Menu size={18} /></button><div><div className="text-[10px] font-bold uppercase tracking-widest text-sky-600">Component 02 · Step 2</div><div className="text-sm font-bold text-slate-900 dark:text-white">{title}</div></div></div>
    <div className="flex items-center gap-2"><span className="hidden items-center gap-2 rounded-xl border border-sky-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 sm:flex dark:bg-navy-900 dark:text-slate-200"><span className="h-2 w-2 rounded-full bg-sky-500" />{caseLabel}</span><Link to="/applicant-assessment?flow=assessment" className="hidden items-center gap-1 rounded-xl border border-sky-200 bg-white px-3 py-2 text-xs font-bold text-blue-700 sm:inline-flex"><ArrowLeft size={14} />Step 1</Link><Link to="/financial-wellbeing?flow=assessment" className="inline-flex items-center gap-1 rounded-xl bg-gradient-to-r from-sky-500 to-blue-600 px-3 py-2 text-xs font-bold text-white">Step 3<ArrowRight size={14} /></Link></div>
  </header>;
}

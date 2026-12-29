import { useState } from "react";
import { Outlet, useLocation, useParams } from "react-router-dom";
import { X } from "lucide-react";
import { useLoanCase } from "../context/LoanCaseContext";
import Component02Header from "./Component02Header";
import Component02Sidebar, { component02Items } from "./Component02Sidebar";
import AssessmentProgressBar from "../components/AssessmentProgressBar";
import { Component02WorkspaceProvider } from "./WorkspaceContext";

export default function Component02Layout() {
  const { caseId = "current" } = useParams();
  const location = useLocation();
  const { loanCase } = useLoanCase();
  const [mobileOpen, setMobileOpen] = useState(false);
  const current = component02Items.find(([slug]) => location.pathname.endsWith(`/${slug}`)) || component02Items[0];
  const caseLabel = /^\d+$/.test(caseId) ? `Case ${caseId}` : loanCase.applicantReference;
  const sidebar = <Component02Sidebar caseId={caseId} caseLabel={caseLabel} onNavigate={() => setMobileOpen(false)} />;

  return <div className="min-h-screen bg-slate-50 dark:bg-navy-950 lg:flex">
    <aside className="hidden w-72 shrink-0 lg:fixed lg:inset-y-0 lg:block">{sidebar}</aside>
    {mobileOpen && <div className="fixed inset-0 z-50 flex lg:hidden"><button aria-label="Close Component 02 navigation" className="absolute inset-0 bg-slate-950/60" onClick={() => setMobileOpen(false)} /><aside className="relative z-10 w-72 max-w-[85vw]">{sidebar}<button onClick={() => setMobileOpen(false)} aria-label="Close sidebar" className="absolute right-3 top-3 rounded-lg p-2 text-white"><X size={18} /></button></aside></div>}
    <main className="min-w-0 flex-1 lg:ml-72">
      <Component02Header title={current[1]} caseLabel={caseLabel} onOpenSidebar={() => setMobileOpen(true)} />
      <Component02WorkspaceProvider><div className="mx-auto max-w-7xl space-y-6 px-4 py-5 sm:px-6 lg:px-8 lg:py-7"><AssessmentProgressBar currentStep={2} /><Outlet /></div></Component02WorkspaceProvider>
    </main>
  </div>;
}

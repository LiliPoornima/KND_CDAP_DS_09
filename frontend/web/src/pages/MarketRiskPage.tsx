import { useEffect, useState } from "react";
import { Globe, Info } from "lucide-react";
import { apiGet } from "../api/client";
import PageHeader from "../components/PageHeader";

export default function MarketRiskPage() {
  const [status, setStatus] = useState<{
    component: string;
    status: string;
    message: string;
  } | null>(null);

  useEffect(() => {
    apiGet<{ component: string; status: string; message: string }>("/api/market-risk/status")
      .then(setStatus)
      .catch(() => {});
  }, []);

  return (
    <div className="mx-auto max-w-5xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      <PageHeader
        eyebrow="Component 03 · Macroeconomic Context"
        title={status?.component || "Component 03 · Market Risk Analysis"}
        subtitle="External market and macroeconomic risk indicators for institutional lending context."
      />

      <div className="rounded-3xl border border-sky-200 bg-gradient-to-br from-white to-sky-50 p-8 shadow-sm">
        <div className="flex items-start gap-4">
          <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl bg-sky-100 text-blue-700">
            <Globe className="h-6 w-6" />
          </div>
          <div className="space-y-2">
            <div className="inline-flex items-center gap-1.5 rounded-full bg-blue-100 px-3 py-1 text-xs font-bold text-blue-800">
              <Info className="h-3.5 w-3.5" />
              Status: Reserved Integration Slot
            </div>
            <h2 className="text-xl font-bold text-slate-900">Market Risk Frontend Not Implemented</h2>
            <p className="text-sm leading-relaxed text-slate-600">
              {status?.message ||
                "A Market Risk assessment frontend is not implemented in this project yet. The existing navigation destination remains available without altering backend logic."}
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

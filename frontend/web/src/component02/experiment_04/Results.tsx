type Dimension = {points:number|null; reference:number; gap:number|null; evidence:string[]};
export type Result = {
  status:"complete"|"partial"; profile_id:string|null; profile_name:string|null;
  case_id?:number; recorded?:boolean; assessment_id:string;
  dimensions:Record<string,Dimension>; top_gaps:string[]; summary:string;
  recommendations:{rule:string; dimension:string; reasons:string[]; action:string}[];
  disclaimer:string; applicable:number|null;
  evidence:null|{
    status:string; distance:number; next_distance:number; margin:number; runner_up_name:string;
    shap:null|{scale:string; interpretation:string; top:{dimension:string; contribution:number; direction:string; score:number}[]}
  };
};

const descriptions:Record<string,string> = {
  "C02-P00":"This group reports limited access, digital payment activity and phone protection.",
  "C02-P01":"This group uses financial services but reports fewer phone protection practices.",
  "C02-P02":"Phone connectivity and protection are common in this group, while account access and digital use are less common.",
  "C02-P03":"This group reports broad participation across all five dimensions. Individual support needs can still vary."
};
const panel = "rounded-3xl border border-sky-100 bg-white p-5 shadow-sm dark:border-sky-900 dark:bg-navy-900";
const muted = "text-sm text-slate-600 dark:text-slate-300";

function Gauge({name,d}:{name:string;d:Dimension}) {
  const marker = d.reference*1.8;
  return <div className="rounded-2xl border border-slate-200 px-2 py-4 text-center dark:border-slate-700">
    <h3 className="min-h-10 text-sm font-bold">{name}</h3>
    <svg viewBox="0 0 160 96" className="mx-auto w-full max-w-48" role="img"
      aria-label={name+" "+(d.points===null ? "unavailable" : d.points.toFixed(1)+" out of 100")}>
      <path d="M 16 80 A 64 64 0 0 1 144 80" stroke="#dce6ef" strokeWidth="13" fill="none"/>
      {d.points!==null && <path d="M 16 80 A 64 64 0 0 1 144 80" pathLength="100" strokeDasharray={d.points+" 100"} stroke="#0d9488" strokeWidth="13" fill="none"/>}
      <path d="M 5 80 H 27" transform={"rotate("+marker+" 80 80)"} stroke="#d97706" strokeWidth="3"/>
      <text x="80" y="76" textAnchor="middle" fill="currentColor" fontSize="25" fontWeight="700">{d.points?.toFixed(1) ?? "—"}</text>
    </svg>
    <div className={muted}>Reference {d.reference.toFixed(1)}</div>
    <div className="mt-1 text-sm font-semibold">{d.gap===null ? "Unavailable" : d.gap.toFixed(1)+" pt gap"}</div>
  </div>;
}

export function Results({result:r,description,children}:{
  result:Result; description?:string; children?:React.ReactNode
}) {
  const e = r.evidence;
  return <section className="space-y-5 pb-8" aria-label="Assessment results">
    <div className="rounded-3xl bg-gradient-to-r from-blue-950 to-blue-800 p-6 text-white">
      <div className="text-xs font-bold uppercase tracking-wider text-sky-200">{r.recorded ? "Recorded" : "Unsaved"} · {r.profile_id || "Partial assessment"}</div>
      <h2 className="my-2 text-2xl font-bold">{r.profile_name || "Full profile unavailable"}</h2>
      <p className="text-sm text-blue-50">{description ?? (r.profile_id ? descriptions[r.profile_id] : "Only complete dimensions are shown. Missing answers and unavailable phone questions do not count as zero.")}</p>
    </div>
    <div className={panel}>
      <h2 className="text-lg font-bold">Dimension scores</h2>
      <p className={muted+" mb-4"}>Out of 100 · The amber marker shows the development cohort mean.</p>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-5">
        {Object.entries(r.dimensions).map(([name,d])=><Gauge key={name} name={name} d={d}/>)}
      </div>
      <h3 className="mb-2 mt-5 font-bold">Largest individual gaps</h3>
      {r.top_gaps.length ? <div className="flex flex-wrap gap-3">{r.top_gaps.map(d=>
        <span key={d} className="rounded-lg bg-amber-50 px-3 py-2 text-sm font-semibold text-amber-900">{d} · {r.dimensions[d].gap?.toFixed(1)} points below reference</span>)}</div> : <p>{r.summary}</p>}
    </div>
    {children}
    <div className="grid gap-5 lg:grid-cols-2">
      <section className={panel}><h2 className="text-lg font-bold">Response evidence</h2>
        {Object.entries(r.dimensions).map(([name,d])=><div className="mt-4" key={name}>
          <h3 className="text-sm font-bold">{name}</h3>
          <p className={muted}>{d.evidence.join(" · ") || "Insufficient information"}</p>
        </div>)}
        {r.applicable!==null && <p className={muted+" mt-3"}>Applicable payment activities · {r.applicable}</p>}
      </section>
      <section className={panel}><h2 className="text-lg font-bold">Support options</h2>
        {r.recommendations.map(a=><div key={a.rule} className="mt-4 border-l-2 border-teal-500 pl-3">
          <h3 className="text-sm font-bold">{a.dimension}</h3><p className="my-1 text-sm">{a.action}</p>
          <p className={muted}>{a.reasons.join(" · ")}</p></div>)}
        {!r.recommendations.length && <p className={muted}>No response-specific action was identified.</p>}
      </section>
    </div>
    {e && <section className={panel}>
      <h2 className="text-lg font-bold">Profile boundary</h2>
      <p className={muted}>Assigned distance {e.distance.toFixed(4)} · Next closest group, {e.runner_up_name} ({e.next_distance.toFixed(4)}). A margin of {e.margin.toFixed(4)} separates the two. Smaller margins indicate a closer call.</p>
      <h3 className="mb-2 mt-5 font-bold">Individual SHAP explanation</h3>
      {e.shap ? <><p className={muted}>{e.shap.interpretation}</p>
        {e.shap.top.map(t=><div className="flex flex-wrap justify-between gap-2 border-b border-slate-200 py-3 text-sm dark:border-slate-700" key={t.dimension}>
          <strong>{t.dimension}</strong><span>{t.direction} {e.shap?.scale} by {Math.abs(t.contribution).toFixed(3)}</span>
        </div>)}</> : <p className={muted}>{e.status==="disagreement" ? "The classifier disagreed with the direct profile. " : ""}SHAP unavailable. Use the direct profile and response evidence.</p>}
    </section>}
    <p className={muted}>{r.disclaimer}</p>
  </section>;
}

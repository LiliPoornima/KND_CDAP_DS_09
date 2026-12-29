import { useState } from "react";
import { Link } from "react-router-dom";
import Reveal from "../components/Reveal";
import {
  ArrowRight,
  BarChart3,
  Briefcase,
  CheckCircle2,
  ChevronDown,
  ClipboardCheck,
  Database,
  Globe,
  HelpCircle,
  Landmark,
  Layers,
  Mail,
  MapPin,
  Phone,
  ShieldCheck,
  Smartphone,
  Sparkles,
  UserCheck,
} from "lucide-react";

const HERO_PILLS = [
  { to: "/applicant-assessment", label: "Applicant Screening", icon: ClipboardCheck },
  { to: "/credit-risk", label: "Credit Research", icon: ShieldCheck },
  { to: "/financial-inclusion", label: "Financial Inclusion", icon: Smartphone },
  { to: "/market-risk", label: "Market Risk", icon: Globe },
  { to: "/financial-wellbeing", label: "Financial Well-being", icon: Briefcase },
];

const MODULES = [
  {
    number: "01",
    title: "Credit Risk & Applicant Screening",
    description:
      "Evaluates potential credit default risk for thin-file borrowers with calibrated probabilities, SHAP explanations, counterfactual recourse, and what-if simulation.",
    highlights: [
      "Thin-file applicant assessment & YES/NO screening",
      "SHAP local attribution & counterfactual targets",
      "Multi-dataset fairness & calibration research",
    ],
    primaryTo: "/applicant-assessment",
    primaryLabel: "Open Applicant Screening",
    secondaryTo: "/credit-risk",
    secondaryLabel: "Research Benchmarks",
    icon: ShieldCheck,
  },
  {
    number: "02",
    title: "Digital Financial Inclusion",
    description:
      "Assesses an individual's financial inclusion profile across connectivity, financial access, digital usage, digital safety, and resilience.",
    highlights: [
      "Five-dimensional questionnaire and saved profile assignment",
      "Dimension scores, profile evidence, and missing-input handling",
      "Suggested follow-up actions and PDF report",
    ],
    primaryTo: "/financial-inclusion",
    primaryLabel: "Open Financial Inclusion Assessment",
    icon: Smartphone,
  },
  {
    number: "03",
    title: "Market Risk Analysis",
    description:
      "Examines external macroeconomic and market conditions that may influence financial circumstances and institutional lending decisions.",
    highlights: [
      "Macroeconomic & external lending context",
      "Reserved integration slot in officer workflow",
      "Preserves existing system architecture",
    ],
    primaryTo: "/market-risk",
    primaryLabel: "View Module Status",
    icon: Globe,
  },
  {
    number: "04",
    title: "Financial Well-being Assessment",
    description:
      "Assesses financial capability, saving habits, budgeting, and resilience using CFPB NFWBS models to provide officers with structured context.",
    highlights: [
      "Low / Medium / High well-being classification",
      "Capability gaps, strengths & officer follow-up questions",
      "Interactive What-If simulation & PDF/TXT report",
    ],
    primaryTo: "/financial-wellbeing",
    primaryLabel: "Open Well-being Portal",
    icon: Briefcase,
  },
];

const WORKFLOW_STEPS = [
  {
    step: "1",
    title: "Applicant Approaches Bank",
    desc: "Bank officer collects application details, inclusion indicators, and capability context.",
    icon: UserCheck,
  },
  {
    step: "2",
    title: "Multi-Component Scoring",
    desc: "Credit risk, inclusion, market context, and well-being models evaluate complementary signals.",
    icon: Layers,
  },
  {
    step: "3",
    title: "Explainable AI Insights",
    desc: "SHAP attributions, counterfactuals, and calibration metrics clarify every model output.",
    icon: Sparkles,
  },
  {
    step: "4",
    title: "Bank Officer Review",
    desc: "Officer inspects affordability, capability gaps, and guided follow-up questions.",
    icon: BarChart3,
  },
  {
    step: "5",
    title: "Policy-Aligned Decision",
    desc: "The institution makes the final lending decision under its established credit policy.",
    icon: Landmark,
  },
];

const DATA_SOURCES = [
  "Home Credit, Give Me Some Credit & Taiwan Credit Card Default benchmarks",
  "World Bank Global Findex microdata for 5-dimensional inclusion profiling",
  "CFPB National Financial Well-Being Survey (NFWBS 2016) public dataset",
];

const TRANSPARENCY_CARDS = [
  {
    title: "Credit Risk & Thin-File Screening",
    detail:
      "Outputs calibrated payment-difficulty estimates and counterfactual recourse. Does not replace bureau verification or institutional underwriting.",
  },
  {
    title: "Digital Financial Inclusion",
    detail:
      "Uses five operational dimensions (0–1 scores) and K-Means clustering; incomplete dimensions are flagged explicitly rather than imputed silently.",
  },
  {
    title: "Financial Well-being & Capability",
    detail:
      "Evaluates saving, budgeting, knowledge, and goal planning to surface capability gaps and guide constructive officer-applicant conversations.",
  },
];

const FAQS = [
  {
    q: "Does FinSight AI automatically approve or reject loan applications?",
    a: "No. FinSight AI is strictly a decision-support tool for bank officers. It provides calibrated risk estimates, SHAP explanations, inclusion profiles, and affordability checks while final decisions always follow institutional credit policy.",
  },
  {
    q: "How does thin-file credit screening help applicants with limited credit history?",
    a: "It uses application-only features (income, installment ratio, employment duration, household context, and housing) together with counterfactual recourse options so officers can evaluate underserved applicants transparently.",
  },
  {
    q: "What do the 5 Financial Inclusion dimensions measure?",
    a: "They measure Connectivity, Financial Access, Digital Financial Usage, Digital Safety, and Financial Resilience on operational 0–1 scales, assigning an interpretable K-Means cluster profile and follow-up actions.",
  },
  {
    q: "How does Financial Well-being support lending officers?",
    a: "It classifies financial capability bands (Low, Medium, High), highlights capability gaps and strengths with SHAP drivers, and suggests targeted follow-up questions for applicant interviews.",
  },
];

export default function HomePage() {
  const [openFaq, setOpenFaq] = useState<number | null>(0);
  const [contactSent, setContactSent] = useState(false);
  return (
    <div className="flex flex-col">
      {/* HERO SECTION */}
      <section className="relative overflow-hidden bg-hero-blue text-white">
        <div className="bg-grid-pattern absolute inset-0 opacity-45 pointer-events-none" />
        <div className="relative mx-auto max-w-7xl px-4 pt-12 pb-24 sm:px-6 lg:px-8 lg:pt-16 lg:pb-28">
          <div className="grid items-center gap-12 lg:grid-cols-12">
            {/* Left Copy */}
            <div className="lg:col-span-7 space-y-6">
              <div className="inline-flex items-center gap-2 rounded-full border border-sky-300/30 bg-sky-400/15 px-3.5 py-1.5 text-xs font-semibold uppercase tracking-wider text-sky-200 backdrop-blur-sm">
                <Landmark className="h-3.5 w-3.5 text-sky-300" />
                FinSight AI · Bank Officer Decision Support
              </div>

              <h1 className="text-4xl font-extrabold tracking-tight leading-[1.1] sm:text-5xl lg:text-6xl">
                Smarter lending decisions{" "}
                <span className="bg-gradient-to-r from-sky-300 via-cyan-200 to-blue-200 bg-clip-text text-transparent">
                  for your bank officers.
                </span>
              </h1>

              <p className="max-w-2xl text-base leading-relaxed text-sky-100/90 sm:text-lg">
                FinSight AI brings thin-file credit screening, digital financial inclusion,
                market context, and financial well-being insights into one explainable banking
                workspace.
              </p>

              <div className="flex flex-wrap items-center gap-3.5 pt-1">
                <Link
                  to="/applicant-assessment"
                  className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-sky-400 to-blue-500 px-6 py-3.5 text-sm font-bold text-slate-950 shadow-lg shadow-sky-500/30 transition hover:from-sky-300 hover:to-blue-400"
                >
                  Start Applicant Assessment
                  <ArrowRight className="h-4 w-4" />
                </Link>
                <a
                  href="#how-it-works"
                  className="inline-flex items-center gap-2 rounded-xl border border-sky-300/35 bg-white/10 px-6 py-3.5 text-sm font-semibold text-white backdrop-blur-sm transition hover:bg-white/15"
                >
                  See How It Works
                </a>
              </div>

              <div className="pt-3">
                <p className="text-[11px] font-bold uppercase tracking-widest text-sky-300/90 mb-2.5">
                  Explore the Modules
                </p>
                <div className="flex flex-wrap gap-2">
                  {HERO_PILLS.map((pill) => {
                    const Icon = pill.icon;
                    return (
                      <Link
                        key={pill.to}
                        to={pill.to}
                        className="inline-flex items-center gap-1.5 rounded-full border border-sky-300/25 bg-sky-950/45 px-3.5 py-1.5 text-xs font-medium text-sky-100 backdrop-blur-sm transition hover:border-sky-300/60 hover:bg-sky-800/60"
                      >
                        <Icon className="h-3.5 w-3.5 text-sky-300" />
                        {pill.label}
                      </Link>
                    );
                  })}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-x-4 gap-y-1 pt-2 text-xs text-sky-200/80">
                <span>4 AI Decision Modules</span>
                <span>•</span>
                <span>Built for Bank Officers</span>
                <span>•</span>
                <span>SHAP Explainability &amp; Counterfactuals</span>
              </div>
            </div>

            {/* Right Orbital Visual + Live Animated Metric Cards */}
            <div className="lg:col-span-5 relative flex items-center justify-center">
              <div className="relative flex h-80 w-80 items-center justify-center sm:h-[410px] sm:w-[410px]">
                {/* Ambient Pulsing Glow */}
                <div className="animate-pulse-glow absolute inset-6 rounded-full bg-sky-400/25 blur-2xl pointer-events-none" />

                {/* Outer Rotating Orbital Ring + Glowing Satellite */}
                <div className="animate-spin-slow absolute inset-0 rounded-full border border-sky-300/30 pointer-events-none">
                  <span className="absolute -top-1.5 left-1/2 -translate-x-1/2 h-3 w-3 rounded-full bg-sky-300 shadow-[0_0_14px_rgba(125,211,252,0.95)]" />
                  <span className="absolute -bottom-1 left-1/2 -translate-x-1/2 h-2 w-2 rounded-full bg-blue-300/80" />
                </div>

                {/* Inner Counter-Rotating Dashed Ring + Satellite */}
                <div className="animate-spin-reverse-slow absolute inset-5 rounded-full border border-dashed border-sky-200/35 pointer-events-none">
                  <span className="absolute top-1/2 -right-1.5 -translate-y-1/2 h-2.5 w-2.5 rounded-full bg-cyan-300 shadow-[0_0_12px_rgba(103,232,249,0.95)]" />
                </div>

                {/* Central Photo Orb */}
                <div className="group relative h-64 w-64 overflow-hidden rounded-full border-4 border-sky-200/45 bg-white/10 shadow-2xl shadow-sky-950/60 sm:h-72 sm:w-72">
                  <img
                    src="/assets/images/financial-review.jpg"
                    alt="Bank officers reviewing financial intelligence"
                    className="h-full w-full object-cover transition-transform duration-700 group-hover:scale-105"
                  />
                  <div className="absolute inset-0 bg-gradient-to-t from-blue-950/60 via-transparent to-sky-400/15" />
                  <div className="animate-shimmer-bar absolute inset-y-0 w-1/3 bg-gradient-to-r from-transparent via-white/15 to-transparent skew-x-12 pointer-events-none" />
                </div>

                {/* Floating Card Top-Right: Credit Screening */}
                <div className="hero-float-card animate-float-slow absolute -top-1 -right-2 sm:right-0 rounded-2xl border px-4 py-3 text-slate-900 shadow-2xl shadow-blue-950/25 backdrop-blur-md max-w-[225px] transition duration-300 hover:scale-105 hover:border-sky-300">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-sky-100 text-blue-700">
                        <ShieldCheck className="h-4 w-4" />
                      </span>
                      <span className="text-xs font-bold text-slate-900">Credit Screening</span>
                    </div>
                    <span className="relative flex h-2 w-2">
                      <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
                      <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500" />
                    </span>
                  </div>
                  <p className="mt-1.5 text-[11px] text-slate-500">
                    Calibrated PD &amp; recourse targets
                  </p>
                  <div className="mt-2 flex items-center justify-between rounded-lg bg-sky-50 px-2.5 py-1 text-[10px] font-bold text-blue-800">
                    <span>Policy Cutoff</span>
                    <span className="text-emerald-700">10.0% · Ready</span>
                  </div>
                </div>

                {/* Floating Card Bottom-Right: Financial Well-being */}
                <div className="hero-float-card animate-float-delayed absolute bottom-8 -right-3 sm:-right-5 rounded-2xl border px-4 py-3 text-slate-900 shadow-2xl shadow-blue-950/25 backdrop-blur-md max-w-[225px] transition duration-300 hover:scale-105 hover:border-sky-300">
                  <div className="flex items-center gap-2">
                    <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-blue-100 text-blue-700">
                      <Briefcase className="h-4 w-4" />
                    </span>
                    <span className="text-xs font-bold text-slate-900">Financial Well-being</span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-500">Capability &amp; resilience bands</p>
                  <div className="relative mt-2 h-2 w-full rounded-full bg-sky-100 overflow-hidden">
                    <div className="h-full w-3/4 rounded-full bg-gradient-to-r from-blue-600 via-sky-500 to-cyan-400" />
                    <div className="animate-shimmer-bar absolute inset-y-0 w-1/2 bg-gradient-to-r from-transparent via-white/60 to-transparent" />
                  </div>
                </div>

                {/* Floating Card Bottom-Left: Inclusion Profile */}
                <div className="hero-float-card animate-float-delayed-2 absolute -bottom-1 -left-2 sm:-left-1 rounded-2xl border px-4 py-3 text-slate-900 shadow-2xl shadow-blue-950/25 backdrop-blur-md max-w-[220px] transition duration-300 hover:scale-105 hover:border-sky-300">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-sky-100 text-sky-700">
                        <Smartphone className="h-4 w-4" />
                      </span>
                      <span className="text-xs font-bold text-slate-900">Inclusion Profile</span>
                    </div>
                    {/* Live 5D Equalizer Bars */}
                    <div className="flex items-end gap-0.5 h-4">
                      <span className="animate-eq-1 w-1 h-full origin-bottom rounded-full bg-blue-600" />
                      <span className="animate-eq-2 w-1 h-full origin-bottom rounded-full bg-sky-500" />
                      <span className="animate-eq-3 w-1 h-full origin-bottom rounded-full bg-cyan-400" />
                      <span className="animate-eq-4 w-1 h-full origin-bottom rounded-full bg-blue-500" />
                      <span className="animate-eq-5 w-1 h-full origin-bottom rounded-full bg-sky-400" />
                    </div>
                  </div>
                  <p className="mt-1.5 text-[11px] text-slate-500">5D access &amp; resilience scores</p>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Curved Bottom Wave */}
        <div className="absolute bottom-0 left-0 right-0 overflow-hidden leading-none">
          <svg
            viewBox="0 0 1440 70"
            className="wave-divider-fill h-10 w-full sm:h-14"
            preserveAspectRatio="none"
          >
            <path d="M0,32 C360,74 1080,0 1440,38 L1440,70 L0,70 Z" />
          </svg>
        </div>
      </section>

      {/* MODULES OVERVIEW / DASHBOARD */}
      <section id="modules" className="bg-band-sky-to-white py-16 px-4 sm:px-6 lg:px-8 scroll-mt-20">
        <div className="mx-auto max-w-7xl">
          <Reveal>
            <div className="max-w-2xl">
              <span className="text-xs font-bold uppercase tracking-widest text-blue-600">
                Integrated Banking Suite
              </span>
              <h2 className="mt-2 text-3xl font-extrabold tracking-tight text-slate-900 sm:text-4xl">
                Complementary perspectives for every lending review
              </h2>
              <p className="mt-3 text-base text-slate-600">
                Each module preserves its validated analytical pipeline while presenting clear,
                actionable evidence for bank officers.
              </p>
            </div>
          </Reveal>

          <div className="mt-10 grid gap-6 md:grid-cols-2">
            {MODULES.map((mod, idx) => {
              const Icon = mod.icon;
              return (
                <Reveal key={mod.number} delay={idx * 100}>
                <div
                  className="bg-card-ice flex h-full flex-col justify-between rounded-3xl border border-sky-200/80 p-6 shadow-sm transition hover:-translate-y-0.5 hover:shadow-lg hover:shadow-blue-900/5"
                >
                  <div>
                    <div className="flex items-start gap-3.5">
                      <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl border border-sky-200/80 bg-sky-100/80 text-blue-700">
                        <Icon className="h-5 w-5" />
                      </div>
                      <div className="min-w-0">
                        <div className="text-[11px] font-bold uppercase tracking-[0.14em] text-blue-700">
                          Component {mod.number}
                        </div>
                        <h3 className="mt-0.5 text-xl font-bold text-slate-900">{mod.title}</h3>
                      </div>
                    </div>
                    <p className="mt-3 text-sm leading-relaxed text-slate-600">{mod.description}</p>
                    <ul className="mt-4 space-y-2">
                      {mod.highlights.map((h) => (
                        <li key={h} className="flex items-start gap-2 text-xs text-slate-700">
                          <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-sky-600" />
                          <span>{h}</span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div className="mt-6 flex flex-wrap gap-2 pt-4 border-t border-sky-100">
                    <Link
                      to={mod.primaryTo}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-blue-700 to-sky-500 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:from-blue-800 hover:to-sky-600"
                    >
                      {mod.primaryLabel}
                      <ArrowRight className="h-3.5 w-3.5" />
                    </Link>
                    {mod.secondaryTo && (
                      <Link
                        to={mod.secondaryTo}
                        className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-white px-3.5 py-2 text-xs font-semibold text-blue-700 transition hover:bg-sky-50"
                      >
                        {mod.secondaryLabel}
                      </Link>
                    )}
                  </div>
                </div>
                </Reveal>
              );
            })}
          </div>
        </div>
      </section>

      {/* HOW IT WORKS (BLUE GRADIENT SECTION INSPIRED BY SAMPLE) */}
      <section id="how-it-works" className="bg-section-blue py-16 px-4 text-white sm:px-6 lg:px-8">
        <div className="mx-auto max-w-7xl">
          <Reveal>
            <div className="max-w-2xl">
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-widest text-sky-300">
                <span className="h-0.5 w-6 bg-sky-300 inline-block" />
                How It Works
              </div>
              <h2 className="mt-2 text-3xl font-extrabold tracking-tight sm:text-4xl">
                From applicant intake to an explainable decision in five steps
              </h2>
              <p className="mt-3 text-sm text-sky-100/85 sm:text-base">
                Built to support bank officers with transparent evidence without replacing
                institutional credit policies or professional judgment.
              </p>
            </div>
          </Reveal>

          <div className="relative mt-12">
            <div className="hidden lg:block absolute top-6 left-10 right-10 h-0.5 bg-gradient-to-r from-sky-400/20 via-sky-300/60 to-sky-400/20" />
            <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-5">
              {WORKFLOW_STEPS.map((item, idx) => {
                const Icon = item.icon;
                return (
                  <Reveal key={item.step} delay={idx * 90} className="flex flex-col">
                  <div className="relative flex flex-1 flex-col items-center text-center">
                    <div className="relative z-10 flex h-12 w-12 items-center justify-center rounded-full bg-gradient-to-br from-sky-300 to-blue-400 text-base font-extrabold text-slate-950 shadow-lg shadow-sky-400/30">
                      {item.step}
                    </div>
                    <div className="mt-5 w-full flex-1 rounded-2xl border border-sky-300/20 bg-white/10 p-5 backdrop-blur-sm transition hover:bg-white/15">
                      <div className="mx-auto flex h-9 w-9 items-center justify-center rounded-xl bg-sky-400/15 text-sky-300">
                        <Icon className="h-5 w-5" />
                      </div>
                      <h3 className="mt-3 text-sm font-bold text-white">{item.title}</h3>
                      <p className="mt-2 text-xs leading-relaxed text-sky-100/80">{item.desc}</p>
                    </div>
                  </div>
                  </Reveal>
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {/* DATA SOURCES & GOVERNANCE LIMITS */}
      <section className="bg-band-white-to-sky py-16 px-4 sm:px-6 lg:px-8">
        <div className="mx-auto max-w-7xl">
          <Reveal>
            <div className="max-w-2xl">
              <h2 className="text-3xl font-extrabold tracking-tight text-slate-900">
                Data sources, transparency &amp; decision limits
              </h2>
              <p className="mt-2 text-sm text-slate-600 sm:text-base">
                We show our underlying benchmarks and clearly state what model outputs can and cannot
                tell a lending officer.
              </p>
            </div>
          </Reveal>

          <div className="mt-8 grid gap-6 lg:grid-cols-12">
            <Reveal direction="right" className="lg:col-span-7">
            <div className="h-full rounded-3xl bg-gradient-to-br from-navy-900 via-blue-900 to-sky-800 p-7 text-white shadow-xl">
              <div className="flex items-center gap-3">
                <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-400/20 text-sky-300">
                  <Database className="h-5 w-5" />
                </div>
                <h3 className="text-xl font-bold">Validated Benchmarks &amp; Governance</h3>
              </div>

              <div className="mt-6 space-y-3">
                {DATA_SOURCES.map((src) => (
                  <div
                    key={src}
                    className="flex items-center gap-3 rounded-xl border border-sky-300/15 bg-white/5 px-4 py-3 text-sm text-sky-50"
                  >
                    <span className="h-2 w-2 rounded-full bg-sky-300 shrink-0" />
                    <span>{src}</span>
                  </div>
                ))}
              </div>

              <div className="mt-6 flex items-start gap-2.5 border-t border-sky-300/20 pt-4 text-xs text-sky-200">
                <ShieldCheck className="h-4 w-4 shrink-0 text-sky-300 mt-0.5" />
                <span>
                  <strong>Decision-support notice:</strong> FinSight AI provides supplementary
                  insights. It does not automatically approve or reject loan applications; final
                  lending decisions remain with the bank and its policies.
                </span>
              </div>
            </div>
            </Reveal>

            <div className="lg:col-span-5 flex flex-col justify-between gap-4">
              {TRANSPARENCY_CARDS.map((card, idx) => (
                <Reveal key={card.title} direction="left" delay={idx * 100}>
                  <div className="bg-card-ice rounded-2xl border border-sky-100 p-5 shadow-sm">
                    <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
                      <Database className="h-4 w-4 text-blue-600" />
                      {card.title}
                    </div>
                    <p className="mt-2 text-xs leading-relaxed text-slate-600">{card.detail}</p>
                  </div>
                </Reveal>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* FAQ SECTION */}
      <section id="faq" className="bg-band-sky-to-white py-16 px-4 sm:px-6 lg:px-8 scroll-mt-20">
        <div className="mx-auto max-w-4xl">
          <Reveal>
            <div className="text-center">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-xs font-bold uppercase tracking-wider text-blue-700">
                <HelpCircle className="h-3.5 w-3.5" />
                Frequently Asked Questions
              </span>
              <h2 className="mt-3 text-3xl font-extrabold tracking-tight text-slate-900">
                Answers for bank officers &amp; risk reviewers
              </h2>
            </div>
          </Reveal>

          <div className="mt-8 space-y-3">
            {FAQS.map((item, idx) => {
              const isOpen = openFaq === idx;
              return (
                <Reveal key={item.q} delay={idx * 70}>
                <div
                  className="rounded-2xl border border-sky-100 bg-white shadow-sm overflow-hidden"
                >
                  <button
                    type="button"
                    onClick={() => setOpenFaq(isOpen ? null : idx)}
                    className="flex w-full items-center justify-between gap-4 px-6 py-4 text-left text-sm font-bold text-slate-900 hover:bg-sky-50/50"
                  >
                    <span>{item.q}</span>
                    <ChevronDown
                      className={`h-4 w-4 shrink-0 text-blue-600 transition-transform ${
                        isOpen ? "rotate-180" : ""
                      }`}
                    />
                  </button>
                  {isOpen && (
                    <div className="border-t border-sky-50 px-6 py-4 text-sm leading-relaxed text-slate-600 bg-sky-50/30">
                      {item.a}
                    </div>
                  )}
                </div>
                </Reveal>
              );
            })}
          </div>
        </div>
      </section>

      {/* CONTACT SECTION */}
      <section id="contact" className="bg-band-white-to-sky py-16 px-4 sm:px-6 lg:px-8 scroll-mt-20">
        <div className="mx-auto max-w-7xl">
          <Reveal direction="scale">
          <div className="grid gap-8 rounded-3xl bg-section-blue p-8 text-white shadow-xl lg:grid-cols-12 sm:p-10">
            <div className="lg:col-span-5 space-y-4">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-300/30 bg-sky-400/15 px-3 py-1 text-xs font-bold uppercase tracking-wider text-sky-200">
                Institutional Support
              </span>
              <h2 className="text-3xl font-extrabold tracking-tight">
                Contact the Credit Analytics Desk
              </h2>
              <p className="text-sm leading-relaxed text-sky-100/85">
                Need help interpreting model outputs, calibration thresholds, or officer access?
                Reach out to our banking analytics support team.
              </p>
              <div className="space-y-2.5 pt-2 text-xs text-sky-100">
                <div className="flex items-center gap-2.5">
                  <Mail className="h-4 w-4 text-sky-300" />
                  <span>risk-support@finsight-banking.local</span>
                </div>
                <div className="flex items-center gap-2.5">
                  <Phone className="h-4 w-4 text-sky-300" />
                  <span>+94 11 234 5600 (Officer Desk)</span>
                </div>
                <div className="flex items-center gap-2.5">
                  <MapPin className="h-4 w-4 text-sky-300" />
                  <span>Credit Risk &amp; Inclusion Analytics Center</span>
                </div>
              </div>
            </div>

            <div className="lg:col-span-7">
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  setContactSent(true);
                }}
                className="rounded-2xl border border-sky-300/20 bg-white/10 p-6 backdrop-blur-sm space-y-4"
              >
                {contactSent ? (
                  <div className="rounded-xl bg-sky-400/20 border border-sky-300/40 p-4 text-sm text-sky-100">
                    Your inquiry has been logged for the Credit Analytics Desk.
                  </div>
                ) : (
                  <>
                    <div className="grid gap-4 sm:grid-cols-2">
                      <input
                        type="text"
                        required
                        placeholder="Officer Name"
                        className="w-full rounded-xl border border-sky-200/30 bg-white/95 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none"
                      />
                      <input
                        type="email"
                        required
                        placeholder="Bank Email"
                        className="w-full rounded-xl border border-sky-200/30 bg-white/95 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none"
                      />
                    </div>
                    <textarea
                      rows={3}
                      required
                      placeholder="Describe your lending case or platform question..."
                      className="w-full rounded-xl border border-sky-200/30 bg-white/95 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none"
                    />
                    <button
                      type="submit"
                      className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-sky-400 to-blue-500 px-5 py-2.5 text-sm font-bold text-slate-950 shadow-md hover:from-sky-300 hover:to-blue-400"
                    >
                      Send Message
                      <ArrowRight className="h-4 w-4" />
                    </button>
                  </>
                )}
              </form>
            </div>
          </div>
          </Reveal>
        </div>
      </section>
    </div>
  );
}

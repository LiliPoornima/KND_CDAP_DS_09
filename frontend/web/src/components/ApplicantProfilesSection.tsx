import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  ArrowRight,
  Briefcase,
  Building2,
  CheckCircle2,
  Filter,
  RotateCcw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Smartphone,
  UserCheck,
  Users,
  Wallet,
} from "lucide-react";
import { LoanCaseListItem } from "../context/LoanCaseContext";
import { formatCurrencyAmount } from "../utils/officerSettings";

export interface SampleApplicantProfile {
  reference: string;
  fullName: string;
  age: number;
  occupation: string;
  employmentType: string;
  tenureYears: number;
  branch: string;
  loanPurpose: string;
  requestedAmount: number;
  annualIncome: number;
  dtiRatio: number;
  riskTier: "Low" | "Moderate" | "High";
  defaultProbability: number;
  screeningDecision: "YES" | "Review" | "NO";
  inclusionSegment: string;
  inclusionScore: string;
  wellbeingBand: "High" | "Medium" | "Low";
  keyStrength: string;
  capabilityGap: string;
  officerNote: string;
  isLiveDb?: boolean;
}

const SAMPLE_APPLICANT_PROFILES: SampleApplicantProfile[] = [
  {
    reference: "APP-2026-0418",
    fullName: "Kasun Perera",
    age: 34,
    occupation: "Senior Systems Analyst",
    employmentType: "Salaried · Permanent",
    tenureYears: 6,
    branch: "Colombo Metro",
    loanPurpose: "Personal Expansion Loan",
    requestedAmount: 2400000,
    annualIncome: 3600000,
    dtiRatio: 24,
    riskTier: "Low",
    defaultProbability: 7.8,
    screeningDecision: "YES",
    inclusionSegment: "Digitally Active Saver",
    inclusionScore: "84 / 100",
    wellbeingBand: "High",
    keyStrength: "Consistent monthly saving & 6-month emergency buffer",
    capabilityGap: "No critical capability gaps detected",
    officerNote: "Strong repayment capacity with verified payroll credits.",
  },
  {
    reference: "APP-2026-0421",
    fullName: "Nadeesha Silva",
    age: 29,
    occupation: "Retail Store Owner",
    employmentType: "Self-Employed · Thin-File",
    tenureYears: 3,
    branch: "Kandy City",
    loanPurpose: "Working Capital Facility",
    requestedAmount: 1250000,
    annualIncome: 1920000,
    dtiRatio: 36,
    riskTier: "Moderate",
    defaultProbability: 16.4,
    screeningDecision: "Review",
    inclusionSegment: "Emerging Digital User",
    inclusionScore: "66 / 100",
    wellbeingBand: "Medium",
    keyStrength: "Regular QR & mobile merchant payment history",
    capabilityGap: "Irregular monthly budgeting & low liquid reserve",
    officerNote: "Thin-file applicant; consider structured installment tenure.",
  },
  {
    reference: "APP-2026-0425",
    fullName: "Rohan Fernando",
    age: 42,
    occupation: "Logistics Fleet Supervisor",
    employmentType: "Salaried · Contract",
    tenureYears: 8,
    branch: "Gampaha",
    loanPurpose: "Vehicle & Equipment Loan",
    requestedAmount: 3800000,
    annualIncome: 2400000,
    dtiRatio: 52,
    riskTier: "High",
    defaultProbability: 34.2,
    screeningDecision: "NO",
    inclusionSegment: "Cash-Reliant Borrower",
    inclusionScore: "45 / 100",
    wellbeingBand: "Low",
    keyStrength: "Stable 8-year industry employment history",
    capabilityGap: "High debt-service burden & minimal emergency savings",
    officerNote: "High installment strain; recommend counterfactual restructuring.",
  },
  {
    reference: "APP-2026-0430",
    fullName: "Dilani Jayawardena",
    age: 37,
    occupation: "Registered Nursing Officer",
    employmentType: "Government · Permanent",
    tenureYears: 10,
    branch: "Galle Fort",
    loanPurpose: "Home Improvement Loan",
    requestedAmount: 1800000,
    annualIncome: 2850000,
    dtiRatio: 21,
    riskTier: "Low",
    defaultProbability: 6.1,
    screeningDecision: "YES",
    inclusionSegment: "Digitally Active Saver",
    inclusionScore: "81 / 100",
    wellbeingBand: "High",
    keyStrength: "Disciplined goal planning & steady public-sector income",
    capabilityGap: "Limited formal investment diversification",
    officerNote: "Low-risk profile eligible for standard underwriting approval.",
  },
];

interface ApplicantProfilesSectionProps {
  activeReference: string;
  casesList?: LoanCaseListItem[];
  currencyFormat?: "LKR" | "USD";
  onSelectApplicant: (ref: string) => void;
}

export default function ApplicantProfilesSection({
  activeReference,
  casesList = [],
  currencyFormat = "LKR",
  onSelectApplicant,
}: ApplicantProfilesSectionProps) {
  const navigate = useNavigate();
  const [query, setQuery] = useState("");
  const [riskFilter, setRiskFilter] = useState<"All" | "Low" | "Moderate" | "High">("All");
  const [wellbeingFilter, setWellbeingFilter] = useState<"All" | "High" | "Medium" | "Low">("All");
  const [branchFilter, setBranchFilter] = useState<string>("All");
  const [decisionFilter, setDecisionFilter] = useState<"All" | "YES" | "Review" | "NO">("All");

  const allProfiles = useMemo<SampleApplicantProfile[]>(() => {
    const sampleRefs = new Set(SAMPLE_APPLICANT_PROFILES.map((s) => s.reference));
    const liveProfiles: SampleApplicantProfile[] = casesList
      .filter((c) => !sampleRefs.has(c.applicant_reference))
      .map((c) => {
        const crLabel = c.assessments?.CR_01?.summary_label || "";
        const riskTier: "Low" | "Moderate" | "High" = /high/i.test(crLabel)
          ? "High"
          : /moderate|medium/i.test(crLabel)
          ? "Moderate"
          : "Low";
        const wbLabel = c.assessments?.FC_04?.summary_label || "";
        const wellbeingBand: "High" | "Medium" | "Low" = /low/i.test(wbLabel)
          ? "Low"
          : /high/i.test(wbLabel)
          ? "High"
          : "Medium";
        const reqAmt = c.requested_amount ?? 0;
        const annInc = c.annual_income ?? 0;
        const dti = annInc > 0 ? Math.min(80, Math.round((reqAmt / annInc) * 35)) : 25;
        return {
          reference: c.applicant_reference,
          fullName: c.applicant_name || `Applicant ${c.applicant_reference}`,
          age: 35,
          occupation: "Loan Applicant (PostgreSQL Case)",
          employmentType: c.status,
          tenureYears: 4,
          branch: "Colombo Metro",
          loanPurpose: "Bank Loan Application",
          requestedAmount: reqAmt,
          annualIncome: annInc,
          dtiRatio: dti,
          riskTier,
          defaultProbability: riskTier === "High" ? 28.0 : riskTier === "Moderate" ? 14.0 : 7.5,
          screeningDecision: riskTier === "High" ? "NO" : riskTier === "Moderate" ? "Review" : "YES",
          inclusionSegment: c.assessments?.FI_02?.summary_label || "Pending Inclusion Check",
          inclusionScore: c.assessments?.FI_02 ? "Assessed" : "Pending",
          wellbeingBand,
          keyStrength: c.assessments?.FC_04 ? "Well-being assessment recorded" : "Pending Step 3 screening",
          capabilityGap: c.assessments?.CR_01 ? "Credit risk recorded" : "Awaiting Step 1 screening",
          officerNote: `Live PostgreSQL case · Status: ${c.status}`,
          isLiveDb: true,
        };
      });
    return [...liveProfiles, ...SAMPLE_APPLICANT_PROFILES];
  }, [casesList]);

  const [selectedRef, setSelectedRef] = useState<string>(SAMPLE_APPLICANT_PROFILES[0].reference);

  const branches = useMemo(
    () => Array.from(new Set(allProfiles.map((p) => p.branch))),
    [allProfiles]
  );

  const hasActiveFilters =
    query.trim() !== "" ||
    riskFilter !== "All" ||
    wellbeingFilter !== "All" ||
    branchFilter !== "All" ||
    decisionFilter !== "All";

  function clearFilters() {
    setQuery("");
    setRiskFilter("All");
    setWellbeingFilter("All");
    setBranchFilter("All");
    setDecisionFilter("All");
  }

  const filteredProfiles = useMemo(() => {
    const q = query.trim().toLowerCase();
    return allProfiles.filter((p) => {
      const matchesRisk = riskFilter === "All" || p.riskTier === riskFilter;
      const matchesWellbeing =
        wellbeingFilter === "All" || p.wellbeingBand === wellbeingFilter;
      const matchesBranch = branchFilter === "All" || p.branch === branchFilter;
      const matchesDecision =
        decisionFilter === "All" || p.screeningDecision === decisionFilter;
      const matchesQuery =
        !q ||
        p.fullName.toLowerCase().includes(q) ||
        p.reference.toLowerCase().includes(q) ||
        p.occupation.toLowerCase().includes(q) ||
        p.branch.toLowerCase().includes(q) ||
        p.loanPurpose.toLowerCase().includes(q);
      return (
        matchesRisk &&
        matchesWellbeing &&
        matchesBranch &&
        matchesDecision &&
        matchesQuery
      );
    });
  }, [allProfiles, query, riskFilter, wellbeingFilter, branchFilter, decisionFilter]);

  const selectedProfile =
    filteredProfiles.find((p) => p.reference === selectedRef) ||
    filteredProfiles[0] ||
    allProfiles[0];

  const riskBadgeStyle = (tier: SampleApplicantProfile["riskTier"]) => {
    if (tier === "Low") {
      return "border-emerald-200 bg-emerald-50 text-emerald-700";
    }
    if (tier === "Moderate") {
      return "border-amber-200 bg-amber-50 text-amber-800";
    }
    return "border-rose-200 bg-rose-50 text-rose-700";
  };

  function handleLoadForAssessment(reference: string) {
    onSelectApplicant(reference);
    navigate("/applicant-assessment?flow=assessment");
  }

  return (
    <section
      id="applicant-profiles"
      className="rounded-2xl border border-sky-200/80 bg-white p-6 shadow-sm space-y-5 sm:p-7"
    >
      {/* Header */}
      <div className="flex flex-col gap-3 border-b border-sky-100 pb-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-100 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-blue-800">
            <Users className="h-3.5 w-3.5" />
            Sample Portfolio · Applicant Profiles
          </span>
          <h2 className="mt-2 text-xl font-bold text-slate-900">
            Loan Applicant Profiles Directory
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Inspect borrower demographics, repayment capacity, and 3-step AI decision-support summaries before underwriting.
          </p>
        </div>

        <div className="flex items-center gap-2 self-start sm:self-auto">
          <span className="rounded-xl border border-sky-200 bg-sky-50/70 px-3 py-1.5 text-xs font-semibold text-blue-800">
            Showing {filteredProfiles.length} of {allProfiles.length} profiles
          </span>
          {hasActiveFilters && (
            <button
              type="button"
              onClick={clearFilters}
              className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:bg-sky-50"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
          )}
        </div>
      </div>

      {/* Filter & Search Toolbar */}
      <div className="rounded-xl border border-sky-100 bg-sky-50/40 p-3.5 space-y-3">
        <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-blue-800">
          <Filter className="h-3.5 w-3.5" />
          Filter Applicants
        </div>
        <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
          <div className="relative sm:col-span-2 lg:col-span-2">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search name, ID, occupation, branch..."
              className="w-full rounded-xl border border-sky-200 bg-white py-2 pl-8 pr-3 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
            />
          </div>

          <select
            aria-label="Filter by Credit Risk Tier"
            value={riskFilter}
            onChange={(e) =>
              setRiskFilter(e.target.value as "All" | "Low" | "Moderate" | "High")
            }
            className="rounded-xl border border-sky-200 bg-white px-3 py-2 text-xs font-medium text-slate-800 focus:border-blue-600 focus:outline-none"
          >
            <option value="All">All Risk Tiers</option>
            <option value="Low">Low Risk</option>
            <option value="Moderate">Moderate Risk</option>
            <option value="High">High Risk</option>
          </select>

          <select
            aria-label="Filter by Financial Well-being"
            value={wellbeingFilter}
            onChange={(e) =>
              setWellbeingFilter(e.target.value as "All" | "High" | "Medium" | "Low")
            }
            className="rounded-xl border border-sky-200 bg-white px-3 py-2 text-xs font-medium text-slate-800 focus:border-blue-600 focus:outline-none"
          >
            <option value="All">All Well-being Bands</option>
            <option value="High">High Well-being</option>
            <option value="Medium">Medium Well-being</option>
            <option value="Low">Low Well-being</option>
          </select>

          <div className="grid grid-cols-2 gap-2">
            <select
              aria-label="Filter by Branch"
              value={branchFilter}
              onChange={(e) => setBranchFilter(e.target.value)}
              className="rounded-xl border border-sky-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-800 focus:border-blue-600 focus:outline-none"
            >
              <option value="All">All Branches</option>
              {branches.map((branch) => (
                <option key={branch} value={branch}>
                  {branch}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by Screening Decision"
              value={decisionFilter}
              onChange={(e) =>
                setDecisionFilter(e.target.value as "All" | "YES" | "Review" | "NO")
              }
              className="rounded-xl border border-sky-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-800 focus:border-blue-600 focus:outline-none"
            >
              <option value="All">All Decisions</option>
              <option value="YES">YES</option>
              <option value="Review">Review</option>
              <option value="NO">NO</option>
            </select>
          </div>
        </div>
      </div>

      {/* Master-Detail Grid */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left: Applicant List */}
        <div className="space-y-2.5 lg:col-span-5">
          {filteredProfiles.length === 0 ? (
            <div className="rounded-xl border border-dashed border-sky-200 bg-sky-50/40 p-6 text-center text-xs text-slate-500">
              No applicant profiles match your search criteria.
            </div>
          ) : (
            filteredProfiles.map((profile) => {
              const isSelected = selectedProfile.reference === profile.reference;
              const isActiveCase = activeReference === profile.reference;
              const initials = profile.fullName
                .split(" ")
                .map((n) => n[0])
                .slice(0, 2)
                .join("")
                .toUpperCase();

              return (
                <button
                  key={profile.reference}
                  type="button"
                  onClick={() => setSelectedRef(profile.reference)}
                  className={`w-full rounded-xl border p-3.5 text-left transition ${
                    isSelected
                      ? "border-blue-600 bg-sky-50/70 shadow-sm"
                      : "border-sky-100 bg-white hover:border-sky-300 hover:bg-slate-50/80"
                  }`}
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex items-center gap-3 min-w-0">
                      <div
                        className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl text-xs font-bold ${
                          isSelected
                            ? "bg-blue-700 text-white"
                            : "bg-sky-100 text-blue-800"
                        }`}
                      >
                        {initials}
                      </div>
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="truncate text-sm font-bold text-slate-900">
                            {profile.fullName}
                          </span>
                          {isActiveCase && (
                            <span className="rounded-full bg-blue-100 px-2 py-0.5 text-[10px] font-bold text-blue-800">
                              Active
                            </span>
                          )}
                        </div>
                        <div className="truncate text-xs text-slate-500">
                          {profile.reference} · {profile.occupation}
                        </div>
                      </div>
                    </div>

                    <span
                      className={`shrink-0 rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${riskBadgeStyle(
                        profile.riskTier
                      )}`}
                    >
                      {profile.riskTier} Risk
                    </span>
                  </div>

                  <div className="mt-3 flex items-center justify-between border-t border-sky-100/80 pt-2.5 text-[11px] text-slate-600">
                    <span>
                      Requested:{" "}
                      <strong className="text-slate-900">
                        {formatCurrencyAmount(profile.requestedAmount, currencyFormat)}
                      </strong>
                    </span>
                    <span>
                      DTI: <strong className="text-slate-900">{profile.dtiRatio}%</strong> ·{" "}
                      {profile.branch}
                    </span>
                  </div>
                </button>
              );
            })
          )}
        </div>

        {/* Right: Selected Applicant Dossier */}
        <div className="rounded-2xl border border-sky-200/80 bg-gradient-to-br from-slate-50/70 via-white to-sky-50/50 p-5 lg:col-span-7 space-y-5">
          {/* Identity Header */}
          <div className="flex flex-col gap-3 border-b border-sky-100 pb-4 sm:flex-row sm:items-start sm:justify-between">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-lg font-bold text-slate-900">
                  {selectedProfile.fullName}
                </h3>
                <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-xs font-semibold text-slate-700">
                  {selectedProfile.reference}
                </span>
                <span
                  className={`rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${riskBadgeStyle(
                    selectedProfile.riskTier
                  )}`}
                >
                  {selectedProfile.riskTier} Risk ({selectedProfile.defaultProbability}% PD)
                </span>
              </div>
              <p className="mt-1 text-xs text-slate-600">
                {selectedProfile.occupation} · {selectedProfile.employmentType} ·{" "}
                {selectedProfile.tenureYears} yrs tenure
              </p>
            </div>

            <button
              type="button"
              onClick={() => handleLoadForAssessment(selectedProfile.reference)}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-blue-700 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-blue-800 shrink-0"
            >
              Load Into Assessment
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>

          {/* Financial & KYC Metrics */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-xl border border-sky-100 bg-white p-3">
              <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
                <Briefcase className="h-3.5 w-3.5 text-blue-600" />
                Loan Purpose
              </div>
              <div className="mt-1 text-xs font-bold text-slate-900">
                {selectedProfile.loanPurpose}
              </div>
            </div>
            <div className="rounded-xl border border-sky-100 bg-white p-3">
              <div className="text-[11px] font-medium text-slate-500">Requested Amount</div>
              <div className="mt-1 text-sm font-bold text-slate-900">
                {formatCurrencyAmount(selectedProfile.requestedAmount, currencyFormat)}
              </div>
            </div>
            <div className="rounded-xl border border-sky-100 bg-white p-3">
              <div className="text-[11px] font-medium text-slate-500">Annual Income</div>
              <div className="mt-1 text-sm font-bold text-slate-900">
                {formatCurrencyAmount(selectedProfile.annualIncome, currencyFormat)}
              </div>
            </div>
            <div className="rounded-xl border border-sky-100 bg-white p-3">
              <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
                <Building2 className="h-3.5 w-3.5 text-blue-600" />
                Branch · Age
              </div>
              <div className="mt-1 text-xs font-bold text-slate-900">
                {selectedProfile.branch} · {selectedProfile.age} yrs
              </div>
            </div>
          </div>

          {/* 3-Step Decision Support Snapshot */}
          <div className="grid gap-3 sm:grid-cols-3">
            <div className="rounded-xl border border-sky-100 bg-white p-3.5 space-y-1.5">
              <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-blue-800">
                {selectedProfile.riskTier === "High" ? (
                  <ShieldAlert className="h-3.5 w-3.5 text-rose-600" />
                ) : (
                  <ShieldCheck className="h-3.5 w-3.5 text-blue-600" />
                )}
                Credit Risk
              </div>
              <div className="text-sm font-bold text-slate-900">
                Screening: {selectedProfile.screeningDecision}
              </div>
              <div className="text-[11px] text-slate-600">
                DTI Ratio: <strong>{selectedProfile.dtiRatio}%</strong> · Default PD{" "}
                <strong>{selectedProfile.defaultProbability}%</strong>
              </div>
            </div>

            <div className="rounded-xl border border-sky-100 bg-white p-3.5 space-y-1.5">
              <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-blue-800">
                <Smartphone className="h-3.5 w-3.5 text-sky-600" />
                Inclusion
              </div>
              <div className="text-sm font-bold text-slate-900">
                {selectedProfile.inclusionSegment}
              </div>
              <div className="text-[11px] text-slate-600">
                Access Index: <strong>{selectedProfile.inclusionScore}</strong>
              </div>
            </div>

            <div className="rounded-xl border border-sky-100 bg-white p-3.5 space-y-1.5">
              <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-blue-800">
                <Wallet className="h-3.5 w-3.5 text-emerald-600" />
                Well-being
              </div>
              <div className="text-sm font-bold text-slate-900">
                {selectedProfile.wellbeingBand} Well-being
              </div>
              <div className="text-[11px] text-slate-600">
                {selectedProfile.capabilityGap}
              </div>
            </div>
          </div>

          {/* Strengths & Officer Guidance */}
          <div className="rounded-xl border border-sky-200/70 bg-white p-4 space-y-2 text-xs">
            <div className="flex items-start gap-2 text-slate-700">
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600 mt-0.5" />
              <span>
                <strong className="text-slate-900">Key Strength:</strong>{" "}
                {selectedProfile.keyStrength}
              </span>
            </div>
            <div className="flex items-start gap-2 text-slate-700">
              <UserCheck className="h-4 w-4 shrink-0 text-blue-600 mt-0.5" />
              <span>
                <strong className="text-slate-900">Officer Underwriting Note:</strong>{" "}
                {selectedProfile.officerNote}
              </span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

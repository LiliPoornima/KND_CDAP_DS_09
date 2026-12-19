import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  Calculator,
  CheckCircle2,
  AlertTriangle,
  RotateCcw,
} from "lucide-react";
import { LoanCaseState } from "../context/LoanCaseContext";
import { formatCurrencyAmount, OfficerPreferences } from "../utils/officerSettings";

interface LoanCalculatorSectionProps {
  loanCase: LoanCaseState;
  prefs: OfficerPreferences;
}

export default function LoanCalculatorSection({
  loanCase,
  prefs,
}: LoanCalculatorSectionProps) {
  const initialAmount = loanCase.creditRisk?.requestedCredit || 2500000;
  const initialMonthlyIncome = loanCase.creditRisk?.income
    ? Math.round(loanCase.creditRisk.income / 12)
    : 300000;

  const [loanAmount, setLoanAmount] = useState<number>(initialAmount);
  const [annualRate, setAnnualRate] = useState<number>(11.5);
  const [tenureValue, setTenureValue] = useState<number>(5);
  const [tenureUnit, setTenureUnit] = useState<"years" | "months">("years");

  const [monthlyIncome, setMonthlyIncome] = useState<number>(initialMonthlyIncome);
  const [existingDebt, setExistingDebt] = useState<number>(35000);
  const [monthlyExpenses, setMonthlyExpenses] = useState<number>(85000);

  const maxLoanAmount = prefs.currencyFormat === "USD" ? 500000 : 25000000;
  const loanStep = prefs.currencyFormat === "USD" ? 5000 : 50000;

  const calc = useMemo(() => {
    const totalMonths =
      tenureUnit === "years"
        ? Math.max(1, Math.round(tenureValue * 12))
        : Math.max(1, Math.round(tenureValue));
    const monthlyRate = annualRate / 100 / 12;

    let emi = 0;
    if (monthlyRate === 0) {
      emi = loanAmount / totalMonths;
    } else {
      const factor = Math.pow(1 + monthlyRate, totalMonths);
      emi = (loanAmount * monthlyRate * factor) / (factor - 1);
    }

    const totalPayable = emi * totalMonths;
    const totalInterest = Math.max(0, totalPayable - loanAmount);
    const totalDebtService = existingDebt + emi;
    const dtiRatio = monthlyIncome > 0 ? (totalDebtService / monthlyIncome) * 100 : 0;
    const disposableIncome =
      monthlyIncome - monthlyExpenses - existingDebt - emi;

    const interestShare = totalPayable > 0 ? (totalInterest / totalPayable) * 100 : 0;

    return {
      totalMonths,
      emi,
      totalPayable,
      totalInterest,
      dtiRatio,
      disposableIncome,
      interestShare,
    };
  }, [loanAmount, annualRate, tenureValue, tenureUnit, monthlyIncome, existingDebt, monthlyExpenses]);

  const dtiStatus =
    calc.dtiRatio <= 35
      ? {
          label: "Healthy DTI (≤ 35%)",
          badgeClass: "border-emerald-200 bg-emerald-50 text-emerald-700",
          isHealthy: true,
        }
      : calc.dtiRatio < 50
      ? {
          label: "Moderate Strain (36–49%)",
          badgeClass: "border-amber-200 bg-amber-50 text-amber-800",
          isHealthy: false,
        }
      : {
          label: "High DTI Strain (≥ 50%)",
          badgeClass: "border-rose-200 bg-rose-50 text-rose-700",
          isHealthy: false,
        };

  // SVG Donut math (radius = 64, circumference = 2 * pi * 64 ≈ 402.12)
  const radius = 64;
  const circumference = 2 * Math.PI * radius;
  const interestArc = (calc.interestShare / 100) * circumference;
  const principalArc = circumference - interestArc;

  function handleReset() {
    setLoanAmount(prefs.currencyFormat === "USD" ? 150000 : 2500000);
    setAnnualRate(11.5);
    setTenureValue(5);
    setTenureUnit("years");
    setMonthlyIncome(prefs.currencyFormat === "USD" ? 8500 : 300000);
    setExistingDebt(prefs.currencyFormat === "USD" ? 800 : 35000);
    setMonthlyExpenses(prefs.currencyFormat === "USD" ? 2500 : 85000);
  }

  return (
    <section
      id="loan-calculator"
      className="overflow-hidden rounded-2xl border border-sky-200/80 bg-white shadow-sm"
    >
      {/* Royal Blue to Sky Blue Gradient Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-blue-600/20 bg-gradient-to-r from-blue-800 via-blue-700 to-sky-500 px-6 py-5 text-white">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-white/25 bg-white/15 px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-sky-50 backdrop-blur-sm">
            <Calculator className="h-3.5 w-3.5" />
            Loan Affordability
          </span>
          <h2 className="mt-2 text-xl font-bold tracking-tight text-white">
            Loan Affordability Calculator
          </h2>
          <p className="mt-0.5 text-xs text-sky-100">
            Estimate monthly installments, total interest, DTI ratio, and post-repayment disposable income.
          </p>
        </div>

        <button
          type="button"
          onClick={handleReset}
          className="inline-flex items-center gap-1.5 rounded-xl border border-white/30 bg-white/15 px-3.5 py-2 text-xs font-semibold text-white backdrop-blur-sm transition hover:bg-white/25"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Reset
        </button>
      </div>

      <div className="grid gap-6 p-6 lg:grid-cols-12">
        {/* Left: Loan & Borrower Affordability Inputs */}
        <div className="space-y-5 lg:col-span-6">
          {/* Requested Loan Amount */}
          <div className="rounded-xl border border-sky-100 bg-sky-50/30 p-4 space-y-2.5">
            <div className="flex items-center justify-between gap-3">
              <label className="text-xs font-bold text-slate-700">
                Requested Loan Amount
              </label>
              <input
                type="number"
                min={0}
                step={loanStep}
                value={loanAmount}
                onChange={(e) => setLoanAmount(Math.max(0, Number(e.target.value) || 0))}
                className="w-40 rounded-lg border border-sky-200 bg-white px-3 py-1.5 text-right text-xs font-bold text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>
            <input
              type="range"
              min={0}
              max={maxLoanAmount}
              step={loanStep}
              value={Math.min(loanAmount, maxLoanAmount)}
              onChange={(e) => setLoanAmount(Number(e.target.value))}
              className="w-full accent-blue-700"
            />
          </div>

          {/* Annual Interest Rate */}
          <div className="rounded-xl border border-sky-100 bg-sky-50/30 p-4 space-y-2.5">
            <div className="flex items-center justify-between gap-3">
              <label className="text-xs font-bold text-slate-700">
                Annual Interest Rate (%)
              </label>
              <input
                type="number"
                min={0}
                max={40}
                step={0.1}
                value={annualRate}
                onChange={(e) =>
                  setAnnualRate(Math.min(40, Math.max(0, Number(e.target.value) || 0)))
                }
                className="w-28 rounded-lg border border-sky-200 bg-white px-3 py-1.5 text-right text-xs font-bold text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>
            <input
              type="range"
              min={0}
              max={30}
              step={0.25}
              value={Math.min(annualRate, 30)}
              onChange={(e) => setAnnualRate(Number(e.target.value))}
              className="w-full accent-blue-700"
            />
          </div>

          {/* Loan Tenure */}
          <div className="rounded-xl border border-sky-100 bg-sky-50/30 p-4 space-y-2.5">
            <div className="flex items-center justify-between gap-3">
              <label className="text-xs font-bold text-slate-700">Loan Tenure</label>
              <div className="flex items-center gap-1.5">
                <input
                  type="number"
                  min={1}
                  max={tenureUnit === "years" ? 35 : 420}
                  value={tenureValue}
                  onChange={(e) => setTenureValue(Math.max(1, Number(e.target.value) || 1))}
                  className="w-20 rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 text-right text-xs font-bold text-slate-900 focus:border-blue-600 focus:outline-none"
                />
                <select
                  value={tenureUnit}
                  onChange={(e) => {
                    const nextUnit = e.target.value as "years" | "months";
                    if (nextUnit === "months" && tenureUnit === "years") {
                      setTenureValue(tenureValue * 12);
                    } else if (nextUnit === "years" && tenureUnit === "months") {
                      setTenureValue(Math.max(1, Math.round(tenureValue / 12)));
                    }
                    setTenureUnit(nextUnit);
                  }}
                  className="rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 focus:border-blue-600 focus:outline-none"
                >
                  <option value="years">Years</option>
                  <option value="months">Months</option>
                </select>
              </div>
            </div>
            <input
              type="range"
              min={1}
              max={tenureUnit === "years" ? 30 : 360}
              value={Math.min(tenureValue, tenureUnit === "years" ? 30 : 360)}
              onChange={(e) => setTenureValue(Number(e.target.value))}
              className="w-full accent-blue-700"
            />
          </div>

          {/* Borrower Income, Existing Debt & Monthly Expenses */}
          <div className="rounded-xl border border-sky-100 bg-sky-50/30 p-4 space-y-3">
            <div className="text-xs font-bold uppercase tracking-wider text-blue-800">
              Borrower Monthly Cash Flow
            </div>
            <div className="grid gap-3 sm:grid-cols-3">
              <div className="space-y-1">
                <label className="block text-[11px] font-semibold text-slate-600">
                  Monthly Income
                </label>
                <input
                  type="number"
                  min={0}
                  value={monthlyIncome}
                  onChange={(e) => setMonthlyIncome(Math.max(0, Number(e.target.value) || 0))}
                  className="w-full rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 text-xs font-bold text-slate-900 focus:border-blue-600 focus:outline-none"
                />
              </div>

              <div className="space-y-1">
                <label className="block text-[11px] font-semibold text-slate-600">
                  Existing Debt / Mo
                </label>
                <input
                  type="number"
                  min={0}
                  value={existingDebt}
                  onChange={(e) => setExistingDebt(Math.max(0, Number(e.target.value) || 0))}
                  className="w-full rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 text-xs font-bold text-slate-900 focus:border-blue-600 focus:outline-none"
                />
              </div>

              <div className="space-y-1">
                <label className="block text-[11px] font-semibold text-slate-600">
                  Monthly Expenses
                </label>
                <input
                  type="number"
                  min={0}
                  value={monthlyExpenses}
                  onChange={(e) => setMonthlyExpenses(Math.max(0, Number(e.target.value) || 0))}
                  className="w-full rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 text-xs font-bold text-slate-900 focus:border-blue-600 focus:outline-none"
                />
              </div>
            </div>
          </div>
        </div>

        {/* Right: Donut Chart + Affordability Summary */}
        <div className="space-y-5 lg:col-span-6">
          <div className="rounded-xl border border-sky-100 bg-slate-50/50 p-5">
            <div className="flex flex-col items-center gap-6 sm:flex-row sm:justify-around">
              {/* Principal vs Interest Donut */}
              <div className="relative flex h-44 w-44 shrink-0 items-center justify-center">
                <svg viewBox="0 0 160 160" className="h-full w-full -rotate-90">
                  <circle
                    cx="80"
                    cy="80"
                    r={radius}
                    fill="none"
                    stroke="#38bdf8"
                    strokeWidth="18"
                    strokeDasharray={`${principalArc} ${circumference}`}
                  />
                  <circle
                    cx="80"
                    cy="80"
                    r={radius}
                    fill="none"
                    stroke="#f97316"
                    strokeWidth="18"
                    strokeDasharray={`${interestArc} ${circumference}`}
                    strokeDashoffset={-principalArc}
                  />
                </svg>
                <div className="absolute inset-0 flex flex-col items-center justify-center text-center px-4">
                  <span className="text-[10px] font-semibold text-slate-500">
                    Total Payable
                  </span>
                  <span className="text-sm font-extrabold text-slate-900">
                    {formatCurrencyAmount(Math.round(calc.totalPayable), prefs.currencyFormat)}
                  </span>
                </div>
              </div>

              {/* Principal & Interest Legend */}
              <div className="space-y-4 text-xs">
                <div>
                  <div className="flex items-center gap-2 text-slate-500 font-semibold">
                    <span className="h-2.5 w-2.5 rounded-full bg-sky-400" />
                    Principal Amount
                  </div>
                  <div className="mt-0.5 text-base font-bold text-slate-900">
                    {formatCurrencyAmount(Math.round(loanAmount), prefs.currencyFormat)}
                  </div>
                </div>
                <div>
                  <div className="flex items-center gap-2 text-slate-500 font-semibold">
                    <span className="h-2.5 w-2.5 rounded-full bg-orange-500" />
                    Total Interest
                  </div>
                  <div className="mt-0.5 text-base font-bold text-slate-900">
                    {formatCurrencyAmount(Math.round(calc.totalInterest), prefs.currencyFormat)}
                  </div>
                </div>
              </div>
            </div>

            {/* Estimated Monthly Installment */}
            <div className="mt-5 flex items-center justify-between border-t border-sky-100 pt-4">
              <div>
                <div className="text-xs font-bold text-slate-700">
                  Estimated Monthly Installment
                </div>
                <div className="text-[11px] text-slate-500">
                  Over {calc.totalMonths} monthly installments
                </div>
              </div>
              <div className="text-xl font-extrabold text-blue-700">
                {formatCurrencyAmount(Math.round(calc.emi), prefs.currencyFormat)}
              </div>
            </div>
          </div>

          {/* DTI & Disposable Income Cards */}
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-xl border border-sky-100 bg-white p-4 space-y-1.5">
              <div className="text-[11px] font-semibold text-slate-500">
                Debt-to-Income (DTI) Ratio
              </div>
              <div className="text-xl font-extrabold text-slate-900">
                {calc.dtiRatio.toFixed(1)}%
              </div>
              <span
                className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${dtiStatus.badgeClass}`}
              >
                {dtiStatus.isHealthy ? (
                  <CheckCircle2 className="h-3 w-3" />
                ) : (
                  <AlertTriangle className="h-3 w-3" />
                )}
                {dtiStatus.label}
              </span>
            </div>

            <div className="rounded-xl border border-sky-100 bg-white p-4 space-y-1.5">
              <div className="text-[11px] font-semibold text-slate-500">
                Disposable Income After Repayment
              </div>
              <div
                className={`text-xl font-extrabold ${
                  calc.disposableIncome >= 0 ? "text-emerald-700" : "text-rose-700"
                }`}
              >
                {formatCurrencyAmount(Math.round(calc.disposableIncome), prefs.currencyFormat)}
              </div>
              <div className="text-[11px] text-slate-500">
                {calc.disposableIncome >= 0
                  ? "Positive monthly buffer remaining"
                  : "Monthly cash-flow deficit detected"}
              </div>
            </div>
          </div>

          <div className="flex justify-end">
            <Link
              to="/applicant-assessment?flow=assessment"
              className="inline-flex items-center gap-1.5 rounded-xl bg-blue-700 px-4 py-2 text-xs font-semibold text-white transition hover:bg-blue-800"
            >
              Proceed to Step 1 Credit Screening
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
      </div>
    </section>
  );
}

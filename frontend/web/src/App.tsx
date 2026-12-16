import { BrowserRouter, Route, Routes } from "react-router-dom";
import { AuthProvider } from "./context/AuthContext";
import { LoanCaseProvider } from "./context/LoanCaseContext";
import { ThemeProvider } from "./context/ThemeContext";
import Navbar from "./components/Navbar";
import DashboardLayout from "./components/DashboardLayout";
import HomePage from "./pages/HomePage";
import DashboardPage from "./pages/DashboardPage";
import ApplicantCreditPage from "./pages/ApplicantCreditPage";
import CreditRiskPage from "./pages/CreditRiskPage";
import FinancialInclusionPage from "./pages/FinancialInclusionPage";
import FinancialWellbeingPage from "./pages/FinancialWellbeingPage";
import MarketRiskPage from "./pages/MarketRiskPage";

function PublicLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex min-h-screen flex-col">
      <Navbar />
      <main className="flex-1">{children}</main>
      <footer className="border-t border-sky-100 bg-gradient-to-r from-navy-950 via-navy-900 to-blue-900 py-6 text-sky-200">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-2 px-4 text-xs sm:flex-row sm:px-6 lg:px-8">
          <span className="font-semibold text-white">
            FinSight AI · Bank Officer Decision Support Platform
          </span>
          <span>
            Decision-support insights only. Final lending decisions remain with the financial
            institution.
          </span>
        </div>
      </footer>
    </div>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <AuthProvider>
        <LoanCaseProvider>
        <BrowserRouter>
        <Routes>
          <Route
            path="/"
            element={
              <PublicLayout>
                <HomePage />
              </PublicLayout>
            }
          />
          <Route
            path="/dashboard"
            element={
              <DashboardLayout>
                <DashboardPage />
              </DashboardLayout>
            }
          />
          <Route
            path="/applicant-assessment"
            element={
              <DashboardLayout>
                <ApplicantCreditPage />
              </DashboardLayout>
            }
          />
          <Route
            path="/credit-risk"
            element={
              <DashboardLayout>
                <CreditRiskPage />
              </DashboardLayout>
            }
          />
          <Route
            path="/financial-inclusion"
            element={
              <DashboardLayout>
                <FinancialInclusionPage />
              </DashboardLayout>
            }
          />
          <Route
            path="/financial-wellbeing"
            element={
              <DashboardLayout>
                <FinancialWellbeingPage />
              </DashboardLayout>
            }
          />
          <Route
            path="/market-risk"
            element={
              <DashboardLayout>
                <MarketRiskPage />
              </DashboardLayout>
            }
          />
        </Routes>
      </BrowserRouter>
      </LoanCaseProvider>
    </AuthProvider>
    </ThemeProvider>
  );
}

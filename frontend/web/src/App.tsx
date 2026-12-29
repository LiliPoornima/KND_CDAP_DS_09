import { BrowserRouter, Navigate, Route, Routes, useSearchParams } from "react-router-dom";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { LoanCaseProvider } from "./context/LoanCaseContext";
import { useLoanCase } from "./context/LoanCaseContext";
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
import IntegratedAssessmentPage from "./pages/IntegratedAssessmentPage";
import AdminUsersPage from "./pages/AdminUsersPage";
import AdminNotificationsPage from "./pages/AdminNotificationsPage";
import Component02Layout from "./component02/Component02Layout";
import {
  CustomerAssessmentPage,
  FinancialInclusionOverviewPage,
  FiveDimensionInsightsPage,
  CustomerProfilePage,
  InclusionGapsPage,
  ShapExplanationsPage,
  RecommendationsPage,
} from "./component02/pages/index";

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

function RequireAuth({ children }: { children: React.ReactNode }) {
  const { user } = useAuth();
  if (!user) {
    return <Navigate to="/?signin=1" replace />;
  }
  return <DashboardLayout>{children}</DashboardLayout>;
}

function RequireOfficer({ children }: { children: React.ReactNode }) {
  const { user } = useAuth();
  if (!user) return <Navigate to="/?signin=1" replace />;
  return <>{children}</>;
}

function FinancialInclusionRoute() {
  const [searchParams] = useSearchParams();
  const { loanCase } = useLoanCase();
  if (searchParams.get("flow") === "assessment") {
    return <Navigate to={`/assessments/${encodeURIComponent(loanCase.applicantReference)}/component-02/overview`} replace />;
  }
  return <FinancialInclusionPage />;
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
                  <RequireAuth>
                    <DashboardPage />
                  </RequireAuth>
                }
              />
              <Route
                path="/applicant-assessment"
                element={
                  <RequireAuth>
                    <ApplicantCreditPage />
                  </RequireAuth>
                }
              />
              <Route
                path="/credit-risk"
                element={
                  <RequireAuth>
                    <CreditRiskPage />
                  </RequireAuth>
                }
              />
              <Route
                path="/financial-inclusion"
                element={
                  <RequireAuth>
                    <FinancialInclusionRoute />
                  </RequireAuth>
                }
              />
              <Route
                path="/financial-wellbeing"
                element={
                  <RequireAuth>
                    <FinancialWellbeingPage />
                  </RequireAuth>
                }
              />
              <Route
                path="/market-risk"
                element={
                  <RequireAuth>
                    <MarketRiskPage />
                  </RequireAuth>
                }
              />
              <Route
                path="/integrated-assessment"
                element={
                  <RequireAuth>
                    <IntegratedAssessmentPage />
                  </RequireAuth>
                }
              />
              <Route
                path="/admin/users"
                element={
                  <RequireAuth>
                    <AdminUsersPage />
                  </RequireAuth>
                }
              />
              <Route
                path="/admin/notifications"
                element={
                  <RequireAuth>
                    <AdminNotificationsPage />
                  </RequireAuth>
                }
              />
              <Route
                path="/assessments/:caseId/component-02"
                element={
                  <RequireOfficer>
                    <Component02Layout />
                  </RequireOfficer>
                }
              >
                <Route index element={<Navigate to="assessment" replace />} />
                <Route path="assessment" element={<CustomerAssessmentPage />} />
                <Route path="overview" element={<FinancialInclusionOverviewPage />} />
                <Route path="dimensions" element={<FiveDimensionInsightsPage />} />
                <Route path="profile" element={<CustomerProfilePage />} />
                <Route path="gaps" element={<InclusionGapsPage />} />
                <Route path="explanations" element={<ShapExplanationsPage />} />
                <Route path="recommendations" element={<RecommendationsPage />} />
              </Route>
            </Routes>
          </BrowserRouter>
        </LoanCaseProvider>
      </AuthProvider>
    </ThemeProvider>
  );
}

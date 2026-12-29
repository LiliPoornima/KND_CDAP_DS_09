import { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { AuthProvider } from "../context/AuthContext";
import { LoanCaseProvider } from "../context/LoanCaseContext";
import { ThemeProvider } from "../context/ThemeContext";
import App from "../App";
import Component02Layout from "./Component02Layout";
import {
  CustomerAssessmentPage, CustomerProfilePage, FinancialInclusionOverviewPage,
  FiveDimensionInsightsPage, InclusionGapsPage, RecommendationsPage, ShapExplanationsPage,
} from "./pages";

const base = "/assessments/APP-2026-0418/component-02";
const fieldDefinitions: Array<{ key: string; label: string; dimension: string; choices: Array<[number, string]> }> = [
  { key: "con1", label: "Mobile phone ownership", dimension: "Connectivity", choices: [[1,"Yes"],[2,"No"]] },
  { key: "internet_use", label: "Recent internet use", dimension: "Connectivity", choices: [[1,"Yes"],[0,"No"]] },
  { key: "account", label: "Financial account ownership", dimension: "Financial Access", choices: [[1,"Yes"],[0,"No"]] },
  { key: "anydigpayment", label: "Digital payments", dimension: "Digital Financial Usage", choices: [[1,"Yes"],[0,"No"]] },
  { key: "con18", label: "Phone security protection", dimension: "Digital Safety", choices: [[1,"Yes"],[2,"No"]] },
  { key: "saved", label: "Saving money", dimension: "Financial Resilience", choices: [[1,"Yes"],[0,"No"]] },
  { key: "fin24a", label: "Emergency funds", dimension: "Financial Resilience", choices: [[1,"Very difficult"],[2,"Somewhat difficult"],[3,"Not difficult at all"]] },
  { key: "fin24b", label: "Income-loss buffer", dimension: "Financial Resilience", choices: [[1,"Less than 2 weeks"],[2,"About 1 month"],[3,"About 2 months"],[4,"More than 2 months"]] },
];
const fields = fieldDefinitions.map(({ key, label, dimension, choices }) => ({ key, label, dimension, options: [{ value: null, label: "Not available" }, ...choices.map(([value,text]) => ({ value, label: text }))] }));

const completeResult = {
  result: {
    status: "success", dimension_scores: {
      score_connectivity: 0.75, score_financial_access: 1, score_digital_financial_usage: 0.5,
      score_digital_safety: 1, score_financial_resilience: 0.7,
    },
    profile: { cluster_id: 1, profile_name: "Connected and Digitally Included", profile_description: "Model-returned profile description." },
    explanation: {
      dimension_evidence: [{ dimension: "Connectivity", feature: "score_connectivity", individual_score: 0.75, cluster_mean_score: 0.8, difference_from_cluster_mean: -0.05, observation: "Model-returned evidence." }],
      suggested_actions: [{ dimension: "Connectivity", reason: "Model-returned reason.", action: "Review connectivity barriers.", stakeholder: "Providers", monitor: "Later comparable score." }],
    },
    interpretation_limit: "Descriptive profile only.",
  },
  shap_global: [{ cluster_id: 1, feature: "educ", mean_absolute_shap_decision_score: 0.23, rank_within_cluster: 1 }],
};

function response(status: number, data: unknown) {
  return Promise.resolve({ ok: status >= 200 && status < 300, status, json: async () => data } as Response);
}
function mount(element: ReactElement, route = `${base}/overview`) {
  return render(<ThemeProvider><AuthProvider><LoanCaseProvider><MemoryRouter initialEntries={[route]}>{element}</MemoryRouter></LoanCaseProvider></AuthProvider></ThemeProvider>);
}
function componentRoutes() {
  return <Routes><Route path="/assessments/:caseId/component-02" element={<Component02Layout />}>
    <Route path="assessment" element={<CustomerAssessmentPage />} />
    <Route path="overview" element={<FinancialInclusionOverviewPage />} />
    <Route path="dimensions" element={<FiveDimensionInsightsPage />} />
    <Route path="profile" element={<CustomerProfilePage />} />
    <Route path="gaps" element={<InclusionGapsPage />} />
    <Route path="explanations" element={<ShapExplanationsPage />} />
    <Route path="recommendations" element={<RecommendationsPage />} />
  </Route></Routes>;
}
function installApiMock(assessResult: unknown = completeResult) {
  const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/financial-inclusion/individual/schema") return response(200, { fields });
    if (url === "/api/financial-inclusion/individual/assess") return response(200, assessResult);
    if (url === "/api/financial-inclusion/overview") return response(200, { row_count: 100, economy_count: 4, cluster_distribution: [], cluster_names: {}, profile_descriptions: {} });
    return response(503, { detail: "offline" });
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("Simplified Component 02 workflow", () => {
  beforeEach(() => { localStorage.clear(); installApiMock(); });
  afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

  it("uses the selected application reference and exposes the seven insight pages", () => {
    mount(componentRoutes());
    const nav = screen.getByRole("navigation", { name: "Component 02 navigation" });
    expect(within(nav).getAllByRole("link")).toHaveLength(7);
    expect(within(nav).getByRole("link", { name: "Customer Assessment" }).getAttribute("href")).toBe(`${base}/assessment`);
    expect(screen.getAllByText("APP-2026-0418").length).toBeGreaterThan(0);
    expect(screen.getAllByRole("link", { name: /Step 3/ }).some(link => link.getAttribute("href") === "/financial-wellbeing?flow=assessment")).toBe(true);
    expect(screen.queryByText(/server-verified authentication is unavailable/i)).toBeNull();
  });

  it("loads existing assessment inputs and preserves wage/transfer missing states outside scoring", async () => {
    const user = userEvent.setup();
    mount(componentRoutes(), `${base}/assessment`);
    expect(await screen.findByText("Additional wage and transfer responses")).toBeTruthy();
    const wageLabel = screen.getByText("How were wage payments received?", { exact: true }).closest("label");
    const wage = within(wageLabel as HTMLElement).getByRole("combobox");
    await user.selectOptions(wage, "NOT_APPLICABLE");
    expect((wage as HTMLSelectElement).value).toBe("NOT_APPLICABLE");
    expect(screen.getByText(/not part of the existing eight-input scoring endpoint/i)).toBeTruthy();
    expect(localStorage.getItem("finsight_component02_draft")).toBeNull();
  });

  it("calls the existing analytical endpoint and navigates to actual computed results", async () => {
    const user = userEvent.setup();
    const fetchMock = installApiMock();
    mount(componentRoutes(), `${base}/assessment`);
    await screen.findByText("Additional wage and transfer responses");
    for (const field of fields) {
      const label = screen.getByText(field.label, { exact: true }).closest("label");
      expect(label).not.toBeNull();
      await user.selectOptions(within(label as HTMLElement).getByRole("combobox"), "1");
    }
    await user.click(screen.getByRole("button", { name: "Calculate Financial Inclusion Profile" }));
    expect(await screen.findByText("Actual computed customer results")).toBeTruthy();
    expect(screen.getAllByText("Connected and Digitally Included").length).toBeGreaterThan(0);
    expect(fetchMock.mock.calls.some(([url]) => String(url) === "/api/financial-inclusion/individual/assess")).toBe(true);
    expect(fetchMock.mock.calls.some(([url]) => String(url).includes("/api/financial-inclusion/assessments"))).toBe(false);
  });

  it("shows an incomplete-data state and assigns no profile", async () => {
    installApiMock({ result: { status: "incomplete", message: "A dimension is unavailable.", dimension_scores: { score_connectivity: null }, unavailable_dimensions: ["score_connectivity"] }, shap_global: [] });
    const user = userEvent.setup();
    mount(componentRoutes(), `${base}/assessment`);
    await screen.findByText("Additional wage and transfer responses");
    await user.click(screen.getByRole("button", { name: "Calculate Financial Inclusion Profile" }));
    expect(await screen.findByText("Inputs are incomplete. No profile has been assigned.")).toBeTruthy();
    expect(screen.queryByText("Connected and Digitally Included")).toBeNull();
  });

  it("does not show customer scores, gaps, SHAP, profile or recommendations without a computed result", () => {
    mount(componentRoutes(), `${base}/dimensions`);
    expect(screen.getAllByText("Unavailable").length).toBeGreaterThan(0);
    cleanup();
    mount(componentRoutes(), `${base}/profile`);
    expect(screen.getByText("Profile unavailable for incomplete inputs")).toBeTruthy();
    cleanup();
    mount(componentRoutes(), `${base}/gaps`);
    expect(screen.getByText(/No profile-relative customer gaps are available/i)).toBeTruthy();
    cleanup();
    mount(componentRoutes(), `${base}/explanations`);
    expect(screen.getByText("SHAP context unavailable")).toBeTruthy();
    expect(screen.queryByText(/fin11c/i)).toBeNull();
    cleanup();
    mount(componentRoutes(), `${base}/recommendations`);
    expect(screen.getByText("Recommendations unavailable")).toBeTruthy();
  });

  it("uses existing login and redirects only the Step 2 assessment entry while preserving the old dashboard route", () => {
    localStorage.setItem("finsight_officer_session", JSON.stringify({ officerId: "TEST-01", email: "test@example.invalid", role: "Credit Decision Officer", authMode: "local" }));
    window.history.replaceState({}, "", "/financial-inclusion?flow=assessment");
    const first = render(<App />);
    expect(screen.getByRole("heading", { name: "Financial Inclusion Overview" })).toBeTruthy();
    first.unmount();
    window.history.replaceState({}, "", "/financial-inclusion");
    render(<App />);
    expect(screen.getByRole("heading", { name: "Digital Financial Inclusion Assessment" })).toBeTruthy();
  });
});

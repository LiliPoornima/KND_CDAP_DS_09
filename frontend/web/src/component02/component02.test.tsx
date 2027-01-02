import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { AuthProvider } from "../context/AuthContext";
import { LoanCaseProvider } from "../context/LoanCaseContext";
import { ThemeProvider } from "../context/ThemeContext";
import DashboardLayout from "../components/DashboardLayout";
import App from "../App";
import { MODEL_INPUTS, SOURCE_QUESTIONS } from "./assessmentSchema";
import { CustomerAssessmentPage } from "./pages";

const route = "/assessments/APP-2026-0418/component-02";

function response(status: number, data: unknown) {
  return Promise.resolve({ ok: status >= 200 && status < 300, status, json: async () => data } as Response);
}

const partialAssessment = {
  status: "partial_assessment",
  application_reference: "APP-2026-0418",
  form_schema_version: "2O-Y-v2.0",
  assessment_contract_version: "2O-AG-DESIGN-A-PARTIAL-v1.0",
  source_responses: {},
  model_inputs: {},
  dimensions: {
    "connectivity__score": { dimension: "Digital Connectivity", status: "scored", score: 0.75, valid_item_count: 2, minimum_valid_items: 2, unavailable_reason: null },
    "financial_access__score": { dimension: "Financial Access", status: "unavailable", score: null, valid_item_count: 1, minimum_valid_items: 2, unavailable_reason: "Only fin2 is available." },
    "digital_financial_usage__score": { dimension: "Digital Financial Usage", status: "unavailable", score: null, valid_item_count: 0, minimum_valid_items: 2, unavailable_reason: "Verified source inputs are unavailable." },
    "digital_safety__score": { dimension: "Digital Safety", status: "scored", score: 0.5, valid_item_count: 2, minimum_valid_items: 2, unavailable_reason: null },
    "financial_resilience__score": { dimension: "Financial Resilience", status: "scored", score: 0.75, valid_item_count: 2, minimum_valid_items: 2, unavailable_reason: null },
  },
  dimension_scores: {
    "connectivity__score": 0.75,
    "financial_access__score": null,
    "digital_financial_usage__score": null,
    "digital_safety__score": 0.5,
    "financial_resilience__score": 0.75,
  },
  dimension_valid_item_counts: {
    "connectivity__score": 2,
    "financial_access__score": 1,
    "digital_financial_usage__score": 0,
    "digital_safety__score": 2,
    "financial_resilience__score": 2,
  },
  profile: null,
  profile_unavailable_reason: "The original K-Means model requires all five dimension scores.",
  kmeans: { model_stage: "2O-S", cluster_count: 5, used: false, unavailable_reason: "Incomplete scores." },
  gaps: {
    connectivity: { dimension: "connectivity", assessment_status: "scored", score: 0.75, valid_item_count: 2, cohort_relative_gap: 0.05, nonnegative_shortfall: 0.05 },
    financial_access: { dimension: "financial_access", assessment_status: "insufficient_data", score: null, valid_item_count: 1, cohort_relative_gap: null, nonnegative_shortfall: null },
    digital_financial_usage: { dimension: "digital_financial_usage", assessment_status: "insufficient_data", score: null, valid_item_count: 0, cohort_relative_gap: null, nonnegative_shortfall: null },
    digital_safety: { dimension: "digital_safety", assessment_status: "scored", score: 0.5, valid_item_count: 2, cohort_relative_gap: 0.1, nonnegative_shortfall: 0.1 },
    financial_resilience: { dimension: "financial_resilience", assessment_status: "scored", score: 0.75, valid_item_count: 2, cohort_relative_gap: 0.05, nonnegative_shortfall: 0.05 },
  },
  shap: { available: false, reason: "Five complete dimension scores are required." },
  recommendation_status: "partial_assessment",
  recommendations: [],
  recommendation_limitations: [],
  source_blockers: [],
  message: "Calculated three of five dimensions. No overall profile was assigned.",
};

function mountPage() {
  return render(<ThemeProvider><AuthProvider><LoanCaseProvider><MemoryRouter initialEntries={[route]}><Routes><Route path="/assessments/:caseId/component-02" element={<DashboardLayout><CustomerAssessmentPage /></DashboardLayout>} /></Routes></MemoryRouter></LoanCaseProvider></AuthProvider></ThemeProvider>);
}

describe("Component 02 assessment-first workflow", () => {
  beforeEach(() => {
    localStorage.clear();
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      if (String(input) === "/api/component02/v1/assess") return response(200, {
        ...partialAssessment,
      });
      return response(503, { detail: "offline" });
    }));
  });
  afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

  it("retains the 19-variable contract while collecting only approved source questions", () => {
    expect(MODEL_INPUTS).toHaveLength(19);
    expect(new Set(MODEL_INPUTS.map(field => field.key)).size).toBe(19);
    expect(SOURCE_QUESTIONS).toHaveLength(13);
    expect(SOURCE_QUESTIONS.some(field => field.key === "receive_wages" || field.key === "receive_transfers")).toBe(false);
  });

  it("uses the single integrated route and the existing FinSight sidebar", () => {
    mountPage();
    expect(screen.getByRole("heading", { name: "Customer Financial Inclusion Assessment" })).toBeTruthy();
    expect(screen.getByText("3-Step Loan Assessment Progress")).toBeTruthy();
    expect(screen.getByRole("link", { name: /Applicant Credit Risk Assessment/ }).getAttribute("href"))
      .toBe("/applicant-assessment?flow=assessment");
    expect(screen.getByRole("link", { name: /Financial Inclusion Profiling & Gap Analytics/ }).getAttribute("href"))
      .toBe(route);
    expect(screen.getByRole("link", { name: /Explainable Financial Well-being Assessment/ }).getAttribute("href"))
      .toBe("/financial-wellbeing?flow=assessment");
    const nav = screen.getByRole("navigation");
    expect(within(nav).getByRole("link", { name: "Component 02 · Inclusion" }).getAttribute("href")).toBe(route);
    expect(screen.queryByRole("navigation", { name: "Component 02 navigation" })).toBeNull();
    expect(screen.queryByRole("link", { name: "Five-Dimension Insights" })).toBeNull();
    expect(screen.getAllByText("Complete Step 2 assessment").length).toBe(2);
    expect(screen.getAllByText("APP-2026-0418").length).toBeGreaterThan(0);
  });

  it("persists and renders the actual partial result without assigning an incomplete profile", async () => {
    localStorage.setItem("finsight_active_loan_case", JSON.stringify({
      applicantReference: "APP-2026-0418",
      creditRisk: {
        probability: 0.2, threshold: 0.3, recommendation: "YES", riskCategory: "Low Risk",
        requestedCredit: 1000, income: 2000, annuity: 100, affordabilityConcerns: [],
        updatedAt: "test",
      },
      financialInclusion: {
        profileName: "Legacy profile", clusterId: 1, dimensionScores: {},
        suggestedActionsCount: 0, updatedAt: "test",
      },
    }));
    const user = userEvent.setup();
    mountPage();

    expect(screen.getByText("1 of 3 Completed (33%)")).toBeTruthy();
    expect(screen.getAllByText("In Progress").length).toBeGreaterThan(0);
    await user.click(screen.getByRole("button", { name: "Run Financial Inclusion Assessment" }));
    expect(await screen.findByText("Calculated three of five dimensions. No overall profile was assigned.")).toBeTruthy();
    expect(screen.getAllByText("75.0%").length).toBeGreaterThan(0);
    expect(screen.getByText("Profile not assigned.")).toBeTruthy();
    expect(screen.getByText("Five complete dimension scores are required.")).toBeTruthy();
    expect(screen.getByText("2 of 3 Completed (67%)")).toBeTruthy();
    expect(screen.getAllByRole("link", { name: /Continue to Step 3/ }).length).toBe(2);
    const persisted = JSON.parse(localStorage.getItem("finsight_active_loan_case") || "{}");
    expect(persisted.component02Assessment.result.status).toBe("partial_assessment");
    expect(persisted.component02Assessment.sourceResponses.con1.state).toBe("MISSING");
  });

  it("preserves codes, missing states and conditional questionnaire routing", async () => {
    const user = userEvent.setup();
    mountPage();
    expect(screen.getByText("con25", { exact: true })).toBeTruthy();
    expect(screen.queryByLabelText(/past 3 months/i)).toBeNull();
    const internetUse = screen.getByLabelText(/past 7 days/i);
    await user.selectOptions(internetUse, "3");
    expect(screen.getByLabelText(/past 3 months/i)).toBeTruthy();
    expect((document.getElementById("c02-con25") as HTMLSelectElement).value).toBe("MISSING");
    await user.selectOptions(internetUse, "1");
    expect(screen.queryByLabelText(/past 3 months/i)).toBeNull();
    await user.selectOptions(internetUse, "2");
    expect(screen.getByLabelText(/past 3 months/i)).toBeTruthy();
    expect(document.getElementById("c02-receive_wages")).toBeNull();
    expect(document.getElementById("c02-receive_transfers")).toBeNull();
  });

  it("preserves routed states and submits only source responses to the Component 02 endpoint", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.mocked(fetch);
    mountPage();
    await user.click(screen.getByRole("button", { name: "Run Financial Inclusion Assessment" }));
    expect(await screen.findByText(/Calculated three of five dimensions/)).toBeTruthy();
    expect(fetchMock.mock.calls.some(([input]) => String(input) === "/api/financial-inclusion/individual/assess")).toBe(false);
    const request = fetchMock.mock.calls.find(([input]) => String(input) === "/api/component02/v1/assess");
    expect(request).toBeTruthy();
    const payload = JSON.parse(String(request?.[1]?.body));
    expect(payload.application_reference).toBe("APP-2026-0418");
    expect(Object.keys(payload.responses)).toHaveLength(13);
    expect(payload.responses.receive_wages).toBeUndefined();
    expect(payload.responses.receive_transfers).toBeUndefined();
    expect(payload.responses.con1.state).toBe("MISSING");
    expect(payload.responses.con9.state).toBe("NOT_ASKED");
    expect(screen.getByText(/Only fin2 is available/)).toBeTruthy();
  });

  it("keeps Step 1, Step 3 and the legacy Financial Inclusion experience separate", () => {
    localStorage.setItem("finsight_officer_session", JSON.stringify({ officerId: "TEST-01", email: "test@example.invalid", role: "Credit Decision Officer", authMode: "local" }));
    window.history.replaceState({}, "", route);
    const first = render(<App />);
    expect(screen.getByRole("heading", { name: "Customer Financial Inclusion Assessment" })).toBeTruthy();
    expect(screen.getAllByRole("link", { name: /Back to Step 1/ }).some(link => link.getAttribute("href") === "/applicant-assessment?flow=assessment")).toBe(true);
    expect(screen.getAllByText("Complete Step 2 assessment").length).toBeGreaterThan(0);
    first.unmount();
    window.history.replaceState({}, "", "/financial-inclusion");
    render(<App />);
    expect(screen.getByRole("heading", { name: "Digital Financial Inclusion Assessment" })).toBeTruthy();
  });
});

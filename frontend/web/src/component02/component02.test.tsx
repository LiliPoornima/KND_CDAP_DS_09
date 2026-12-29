import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { AuthProvider } from "../context/AuthContext";
import { LoanCaseProvider } from "../context/LoanCaseContext";
import { ThemeProvider } from "../context/ThemeContext";
import DashboardLayout from "../components/DashboardLayout";
import App from "../App";
import { MODEL_INPUTS, SOURCE_QUESTIONS, ADDITIONAL_CODED_QUESTIONS } from "./assessmentSchema";
import { CustomerAssessmentPage } from "./pages";

const route = "/assessments/APP-2026-0418/component-02";

function response(status: number, data: unknown) {
  return Promise.resolve({ ok: status >= 200 && status < 300, status, json: async () => data } as Response);
}

function mountPage() {
  return render(<ThemeProvider><AuthProvider><LoanCaseProvider><MemoryRouter initialEntries={[route]}><Routes><Route path="/assessments/:caseId/component-02" element={<DashboardLayout><CustomerAssessmentPage /></DashboardLayout>} /></Routes></MemoryRouter></LoanCaseProvider></AuthProvider></ThemeProvider>);
}

describe("Component 02 assessment-first workflow", () => {
  beforeEach(() => {
    localStorage.clear();
    vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL) => {
      if (String(input) === "/api/component02/v1/assess") return response(200, {
        status: "NOT_READY", application_reference: "APP-2026-0418",
        message: "The backend withheld scoring because authoritative source definitions are unresolved.",
        source_blockers: [
          { variable: "receive_wages", source: "ts_wg_*", reason: "Wage macro definition unavailable." },
          { variable: "receive_transfers", source: "ts_gt_*", reason: "Transfer macro definition unavailable." },
        ], scores: null, profile: null, gaps: null, shap: null, recommendations: [],
      });
      return response(503, { detail: "offline" });
    }));
  });
  afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

  it("represents the 19-variable contract and approved source-question form", () => {
    expect(MODEL_INPUTS).toHaveLength(19);
    expect(new Set(MODEL_INPUTS.map(field => field.key)).size).toBe(19);
    expect(SOURCE_QUESTIONS).toHaveLength(13);
    expect(ADDITIONAL_CODED_QUESTIONS.map(field => field.key)).toEqual(["receive_wages", "receive_transfers"]);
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
    expect(screen.getAllByText("APP-2026-0418").length).toBeGreaterThan(0);
  });

  it("keeps Step 2 in progress until a Component 02 assessment succeeds", async () => {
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
    expect(screen.getByText("Pending")).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "Run Financial Inclusion Assessment" }));
    expect(await screen.findByText("Assessment not run.")).toBeTruthy();
    expect(screen.getByText("1 of 3 Completed (33%)")).toBeTruthy();
    expect(screen.getByText("Pending")).toBeTruthy();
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
    const wage = document.getElementById("c02-receive_wages") as HTMLSelectElement;
    expect(document.querySelectorAll("#c02-receive_wages")).toHaveLength(1);
    expect(document.querySelectorAll("#c02-receive_transfers")).toHaveLength(1);
    expect(within(wage).getByRole("option", { name: "5 · Don't know / refused" })).toBeTruthy();
    await user.selectOptions(wage, "NOT_ASKED");
    expect((wage as HTMLSelectElement).value).toBe("NOT_ASKED");
    expect(document.getElementById("c02-receive_transfers")).toBeTruthy();
  });

  it("keeps assessment inputs in memory and blocks unsupported scoring without calling the old endpoint", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.mocked(fetch);
    mountPage();
    await user.click(screen.getByRole("button", { name: "Run Financial Inclusion Assessment" }));
    expect(await screen.findByText("Assessment not run.")).toBeTruthy();
    expect(screen.getByText(/authoritative source definitions are unresolved/i)).toBeTruthy();
    expect(screen.getByText(/Wage macro definition unavailable/i)).toBeTruthy();
    expect(fetchMock.mock.calls.some(([input]) => String(input) === "/api/financial-inclusion/individual/assess")).toBe(false);
    const request = fetchMock.mock.calls.find(([input]) => String(input) === "/api/component02/v1/assess");
    expect(request).toBeTruthy();
    const payload = JSON.parse(String(request?.[1]?.body));
    expect(payload.application_reference).toBe("APP-2026-0418");
    expect(Object.keys(payload.responses)).toHaveLength(15);
    expect(localStorage.getItem("finsight_component02_draft")).toBeNull();
    expect(screen.getAllByText("No customer score calculated").length).toBe(5);
    expect(screen.getByText("No recommendations generated.")).toBeTruthy();
  });

  it("keeps Step 1, Step 3 and the legacy Financial Inclusion experience separate", () => {
    localStorage.setItem("finsight_officer_session", JSON.stringify({ officerId: "TEST-01", email: "test@example.invalid", role: "Credit Decision Officer", authMode: "local" }));
    window.history.replaceState({}, "", route);
    const first = render(<App />);
    expect(screen.getByRole("heading", { name: "Customer Financial Inclusion Assessment" })).toBeTruthy();
    expect(screen.getAllByRole("link", { name: /Back to Step 1/ }).some(link => link.getAttribute("href") === "/applicant-assessment?flow=assessment")).toBe(true);
    expect(screen.getAllByRole("link", { name: /Continue to Step 3/ }).some(link => link.getAttribute("href") === "/financial-wellbeing?flow=assessment")).toBe(true);
    first.unmount();
    window.history.replaceState({}, "", "/financial-inclusion");
    render(<App />);
    expect(screen.getByRole("heading", { name: "Digital Financial Inclusion Assessment" })).toBeTruthy();
  });
});

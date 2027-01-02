import {cleanup, fireEvent, render, screen} from "@testing-library/react";
import {MemoryRouter, Route, Routes} from "react-router-dom";
import {afterEach, expect, it, vi} from "vitest";
import {CustomerAssessmentPage} from "./Assessment";
import {ApiError} from "../../api/client";
import {researchRequest as apiGet} from "./researchApi";

const {post, refresh} = vi.hoisted(()=>({post:vi.fn(),refresh:vi.fn()}));
vi.mock("../../context/LoanCaseContext",()=>({
  useLoanCase:()=>({
    dbStatus:{connected:true}, loanCase:{applicantReference:"SAMPLE"},
    casesList:[{case_id:7,applicant_reference:"SAMPLE"}], refreshDatabaseState:refresh
  })
}));
vi.mock("../../api/client",()=>({
  ApiError:class extends Error {
    constructor(message:string, public status:number) { super(message); }
  },
  apiPost:post,
}));
vi.mock("./researchApi",()=>({
  researchRequest:vi.fn(async()=>({version:"04.1",fields:Object.fromEntries(Array.from({length:17},(_,i)=>[
    "f"+i,{question:"Question "+i,dimension:"Digital Connectivity",show_if:{},options:{1:["Yes"]}}
  ]))}))
}));
afterEach(cleanup);

const response = {
  case_id:7, assessment_id:"fixture", status:"complete",profile_id:"C02-P03",
  profile_name:"Broad digital participation",dimensions:{},top_gaps:[], recommendations:[],
  applicable:null, evidence:null
};

function openAssessment() {
  render(<MemoryRouter initialEntries={["/assessments/SAMPLE/component-02"]}>
    <Routes><Route path="/assessments/:caseId/component-02" element={<CustomerAssessmentPage/>}/></Routes>
  </MemoryRouter>);
}

it("automatically recovers when Vite starts before the API",async()=>{
  vi.mocked(apiGet).mockRejectedValueOnce(new ApiError("Proxy unavailable",500));
  openAssessment();
  expect(await screen.findByText(/Retrying automatically/)).toBeTruthy();
  expect(screen.queryByText(/0 of 0/)).toBeNull();
  expect(await screen.findAllByRole("combobox",{}, {timeout:3000})).toHaveLength(17);
  expect(apiGet).toHaveBeenCalledTimes(2);
});

it("reports an unexpected response and allows a manual retry",async()=>{
  vi.mocked(apiGet).mockResolvedValueOnce({version:"04.1",fields:{}});
  openAssessment();
  expect((await screen.findByRole("alert")).textContent).toContain("17 fields");
  fireEvent.click(screen.getByRole("button",{name:"Retry questionnaire"}));
  expect(await screen.findAllByRole("combobox")).toHaveLength(17);
});

async function submit() {
  openAssessment();
  fireEvent.click(screen.getByRole("checkbox",{name:/Record against/}));
  fireEvent.change((await screen.findAllByRole("combobox"))[0],{target:{value:"1"}});
  fireEvent.click(screen.getByRole("button",{name:"Assess and record Step 2"}));
  expect(post).toHaveBeenCalledWith("/api/component02/experiment-04/cases/7/record",
    {scoring_schema_version:"04.1",answers:{f0:1}});
}

it("defaults to unsaved research even with a connected case",async()=>{
  openAssessment();
  fireEvent.change((await screen.findAllByRole("combobox"))[0],{target:{value:"1"}});
  vi.mocked(apiGet).mockResolvedValueOnce({...response,case_id:undefined});
  fireEvent.click(screen.getByRole("button",{name:"Preview assessment"}));
  expect(await screen.findByText("Broad digital participation")).toBeTruthy();
  expect(apiGet).toHaveBeenLastCalledWith("assess",{scoring_schema_version:"04.1",answers:{f0:1}});
  expect(post).not.toHaveBeenCalled();
  expect(refresh).not.toHaveBeenCalled();
});

it("refreshes the active case only after a complete matching receipt",async()=>{
  post.mockResolvedValueOnce({...response, recorded:true});
  await submit();
  expect(await screen.findByText(/Recorded profile/)).toBeTruthy();
  expect(refresh).toHaveBeenCalledWith("SAMPLE");
  expect(screen.getByText("Continue to Step 3 →").getAttribute("href")).toBe("/financial-wellbeing?flow=assessment");
});

it.each([{recorded:false},{recorded:true,case_id:8}])("rejects missing or mismatched save confirmation %j",async overrides=>{
  post.mockResolvedValueOnce({...response,...overrides});
  await submit();
  expect(await screen.findByRole("alert")).toBeTruthy();
  expect(refresh).not.toHaveBeenCalled();
  expect(screen.queryByText(/Recorded profile/)).toBeNull();
});

it("does not complete Step 2 with a partial response",async()=>{
  post.mockResolvedValueOnce({...response,status:"partial",profile_id:null,profile_name:null,recorded:false});
  await submit();
  expect(await screen.findByText("Full profile unavailable")).toBeTruthy();
  expect(refresh).not.toHaveBeenCalled();
  expect(screen.queryByText(/Recorded profile/)).toBeNull();
});

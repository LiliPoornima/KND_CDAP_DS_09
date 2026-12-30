export type AssessmentOption = { code: number; label: string };
export type AssessmentQuestion = {
  key: string;
  dimension: string;
  label: string;
  options: AssessmentOption[];
  showWhen?: (answers: Record<string, string>) => boolean;
  routingNote?: string;
  helpText?: string;
  note?: string;
};
export type Component02ResponseValue = {
  state: "ANSWERED" | "MISSING" | "NOT_ASKED" | "NOT_APPLICABLE" | "DON'T_KNOW" | "REFUSED";
  code?: number;
};
export type Component02SourceBlocker = {
  dimension: string;
  variable: string;
  source: string;
  reason: string;
  missing_source_document: string;
};
export type Component02DimensionResult = {
  dimension: string;
  status: "scored" | "unavailable";
  score: number | null;
  valid_item_count: number;
  minimum_valid_items: number;
  unavailable_reason: string | null;
};
export type Component02Recommendation = {
  recommendation_id: string;
  dimension: string;
  recommendation_title: string;
  recommendation_description: string;
  suggested_bank_officer_action: string;
  suggested_customer_guidance: string;
  priority: string;
  recommendation_reason: string;
  requires_bank_validation: boolean;
};
export type Component02AssessmentApiResponse = {
  status: "success" | "partial_assessment" | "insufficient_data";
  application_reference: string;
  form_schema_version: string;
  assessment_contract_version: string;
  source_responses: Record<string, Component02ResponseValue>;
  model_inputs: Record<string, number | null>;
  dimensions: Record<string, Component02DimensionResult>;
  dimension_scores: Record<string, number | null>;
  dimension_valid_item_counts: Record<string, number>;
  profile: {
    cluster_id: number;
    profile_id: string;
    profile_name: string;
    profile_description: string;
  } | null;
  profile_unavailable_reason: string | null;
  kmeans: {
    model_stage: string;
    cluster_count: number;
    used: boolean;
    unavailable_reason: string | null;
  };
  gaps: Record<string, {
    dimension: string;
    dimension_score_column: string;
    assessment_status: string;
    score: number | null;
    valid_item_count: number | null;
    cohort_reference_mean: number | null;
    cohort_relative_gap: number | null;
    nonnegative_shortfall: number | null;
    direction: "above" | "below" | "equal" | "unavailable";
  }>;
  shap: {
    available: boolean;
    reason?: string;
    explanation?: string;
    explanation_scale?: string;
  };
  recommendation_status: string;
  recommendations: Component02Recommendation[];
  recommendation_limitations: string[];
  source_blockers: Component02SourceBlocker[];
  message: string;
};

const yesNoUnknownRefused = [
  { code: 1, label: "Yes" }, { code: 2, label: "No" },
  { code: 8, label: "Don't know" }, { code: 9, label: "Refused" },
];

// Direct source questions retained from the authoritative 2O-Y-v2.0 schema.
export const SOURCE_QUESTIONS: AssessmentQuestion[] = [
  {
    key: "con1", dimension: "Digital Connectivity",
    label: "Do you have a mobile phone that you use to make and receive personal calls?",
    options: [{ code: 1, label: "Yes" }, { code: 2, label: "No" }, { code: 3, label: "Don't know" }, { code: 4, label: "Refused" }],
  },
  {
    key: "con9", dimension: "Digital Connectivity", label: "What type of mobile phone do you use most?",
    options: [{ code: 1, label: "Smartphone" }, { code: 2, label: "Basic text phone" }, { code: 8, label: "Don't know" }, { code: 9, label: "Refused" }],
    showWhen: a => a.con1 === "1", routingNote: "Ask only when the customer has a phone.",
  },
  {
    key: "con12", dimension: "Digital Connectivity", label: "How often do you use your mobile phone?",
    options: [{ code: 1, label: "Daily" }, { code: 2, label: "Weekly" }, { code: 3, label: "Monthly" }, { code: 4, label: "Less than once a month" }, { code: 7, label: "Never" }, { code: 8, label: "Don't know" }, { code: 9, label: "Refused" }],
    showWhen: a => a.con1 === "1", routingNote: "Ask only when the customer has a phone.",
  },
  {
    key: "con24", dimension: "Digital Connectivity", label: "Have you used the internet in the past 7 days?",
    options: [{ code: 1, label: "Yes" }, { code: 2, label: "No" }, { code: 3, label: "Don't know" }, { code: 4, label: "Refused" }],
  },
  {
    key: "con25", dimension: "Digital Connectivity", label: "If not in the past 7 days, have you used the internet in the past 3 months?",
    options: yesNoUnknownRefused, showWhen: a => ["2", "3", "4"].includes(a.con24),
    routingNote: "Ask after a No, Don't know, or Refused response for the past 7 days.",
  },
  {
    key: "fin2", dimension: "Financial Access", label: "Do you have an ATM or debit card?",
    options: [{ code: 1, label: "Yes" }, { code: 2, label: "No" }, { code: 3, label: "Don't know" }, { code: 4, label: "Refused" }],
  },
  {
    key: "con18", dimension: "Digital Safety", label: "Does your mobile phone have a lock, such as a PIN, password, or fingerprint?",
    options: yesNoUnknownRefused, showWhen: a => a.con1 === "1", routingNote: "Ask only when the customer has a phone.",
    helpText: "Never ask the customer to disclose the PIN, password, or other credential.",
  },
  {
    key: "con19", dimension: "Digital Safety", label: "Can you change your phone PIN or password without help?",
    options: [{ code: 1, label: "Yes, without help" }, { code: 2, label: "No" }, { code: 8, label: "Don't know" }, { code: 9, label: "Refused" }],
    showWhen: a => a.con18 === "1", routingNote: "Ask only when a phone lock is used.",
    helpText: "Do not ask for the PIN or password itself.",
  },
  {
    key: "con21", dimension: "Digital Safety", label: "In the past 12 months, have you received a phone call or text from someone you did not know asking for money?",
    options: yesNoUnknownRefused, showWhen: a => a.con1 === "1", routingNote: "Ask only when the customer has a phone.",
  },
  {
    key: "con23", dimension: "Digital Safety", label: "In the past 12 months, have you received unwanted or offensive messages, photos, or videos on your phone?",
    options: yesNoUnknownRefused, showWhen: a => a.con1 === "1", routingNote: "Ask only when the customer has a phone.",
  },
  {
    key: "fin24", dimension: "Financial Resilience", label: "What would be your main source of emergency money in the next 30 days?",
    options: [{ code: 1, label: "Savings" }, { code: 2, label: "Family, relatives, or friends" }, { code: 3, label: "Money from working" }, { code: 4, label: "Borrowing" }, { code: 5, label: "Sale of assets" }, { code: 6, label: "Other source" }, { code: 7, label: "Could not come up with money" }, { code: 8, label: "Don't know" }, { code: 9, label: "Refused" }],
  },
  {
    key: "fin24a", dimension: "Financial Resilience", label: "How difficult would it be to come up with emergency money in the next 30 days?",
    options: [{ code: 1, label: "Very difficult" }, { code: 2, label: "Somewhat difficult" }, { code: 3, label: "Not difficult at all" }, { code: 4, label: "Don't know" }, { code: 5, label: "Refused" }],
    showWhen: a => ["1", "2", "3", "4", "5", "6"].includes(a.fin24),
    routingNote: "Ask only when the customer says emergency money could be raised from a source.",
  },
  {
    key: "fin24b", dimension: "Financial Resilience", label: "If your household lost its main source of income, how long could it cover expenses?",
    options: [{ code: 1, label: "Less than two weeks" }, { code: 2, label: "About one month" }, { code: 3, label: "About two months" }, { code: 4, label: "More than two months" }, { code: 5, label: "Don't know" }, { code: 6, label: "Refused" }],
  },
];

export const MODEL_INPUTS = [
  { key: "con1", dimension: "Digital Connectivity", status: "Context and routing only; excluded from score" },
  { key: "internet_use", dimension: "Digital Connectivity", status: "Derived from CON24/CON25 using the verified construction" },
  { key: "con9", dimension: "Digital Connectivity", status: "Direct source response; original Scenario A map applied" },
  { key: "con12", dimension: "Digital Connectivity", status: "Direct source response; original Scenario A map applied" },
  { key: "account", dimension: "Financial Access", status: "Unavailable: account/eligibility source inputs are not in the form" },
  { key: "account_mob", dimension: "Financial Access", status: "Unavailable: mobile-account source inputs and routes are not in the form" },
  { key: "fin2", dimension: "Financial Access", status: "Direct source response; alone below the two-item dimension minimum" },
  { key: "anydigpayment", dimension: "Digital Financial Usage", status: "Unavailable: full versioned payment source inputs/routes are not in the form" },
  { key: "pay_utilities", dimension: "Digital Financial Usage", status: "Unavailable: FIN30/FIN31 and eligibility source inputs are not in the form" },
  { key: "receive_wages", dimension: "Digital Financial Usage", status: "Excluded from scoring: official ts_wg_* definitions remain unresolved" },
  { key: "receive_transfers", dimension: "Digital Financial Usage", status: "Excluded from scoring: official ts_gt_* definitions remain unresolved" },
  { key: "domestic_remittances", dimension: "Digital Financial Usage", status: "Unavailable: send/receive source items and survey-version routing are not in the form" },
  { key: "con18", dimension: "Digital Safety", status: "Direct source response; original Scenario A map applied" },
  { key: "con19", dimension: "Digital Safety", status: "Direct source response; original Scenario A map applied" },
  { key: "con21", dimension: "Digital Safety", status: "Direct source response; original Scenario A reverse map applied" },
  { key: "con23", dimension: "Digital Safety", status: "Direct source response; original Scenario A reverse map applied" },
  { key: "saved", dimension: "Financial Resilience", status: "Unavailable: FIN17 source prompts and routes are not collected" },
  { key: "fin24a", dimension: "Financial Resilience", status: "Direct source response; original Scenario A map applied" },
  { key: "fin24b", dimension: "Financial Resilience", status: "Direct source response; original Scenario A map applied" },
] as const;

export const RESPONSE_STATES = [
  { value: "MISSING", label: "Missing / no response recorded" },
  { value: "NOT_ASKED", label: "Not asked" },
  { value: "NOT_APPLICABLE", label: "Not applicable" },
  { value: "DON'T_KNOW", label: "Don't know" },
  { value: "REFUSED", label: "Refused" },
] as const;

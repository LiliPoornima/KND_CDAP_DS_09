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

const yesNoUnknownRefused = [
  { code: 1, label: "Yes" }, { code: 2, label: "No" },
  { code: 8, label: "Don't know" }, { code: 9, label: "Refused" },
];

// Customer source questions from the authoritative 2O-Y-v2.0 assessment schema.
// This form intentionally does not synthesize its constructed model variables.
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

export const ADDITIONAL_CODED_QUESTIONS: AssessmentQuestion[] = [
  {
    key: "receive_wages", dimension: "Digital Financial Usage", label: "How were wage payments received in the past year?",
    options: [
      { code: 1, label: "Received a wage payment into an account" },
      { code: 2, label: "Received a wage payment in cash only" },
      { code: 3, label: "Received a wage payment via another method" },
      { code: 4, label: "Did not receive a wage payment" },
      { code: 5, label: "Don't know / refused" },
    ],
    note: "Response labels supplied by the user. Upstream construction formula is unresolved; this response is not used for scoring.",
    helpText: "Response labels supplied by the user. The official upstream construction remains unresolved.",
  },
  {
    key: "receive_transfers", dimension: "Digital Financial Usage", label: "How were government transfers received in the past year?",
    options: [
      { code: 1, label: "Received government transfers into an account" },
      { code: 2, label: "Received government transfers in cash only" },
      { code: 3, label: "Received government transfers via another method" },
      { code: 4, label: "Did not receive government transfers" },
      { code: 5, label: "Don't know / refused" },
    ],
    note: "Response labels supplied by the user. Upstream construction formula is unresolved; this response is not used for scoring.",
    helpText: "Response labels supplied by the user. The official upstream construction remains unresolved.",
  },
] as const;

export const MODEL_INPUTS = [
  { key: "con1", dimension: "Digital Connectivity", status: "Question in form; contextual only" },
  { key: "internet_use", dimension: "Digital Connectivity", status: "Verified formula from con24/con25; 19-input service not implemented" },
  { key: "con9", dimension: "Digital Connectivity", status: "Question in form; scorer mapping not wired" },
  { key: "con12", dimension: "Digital Connectivity", status: "Question in form; scorer mapping not wired" },
  { key: "account", dimension: "Financial Access", status: "Formula verified; required upstream source inputs are absent from approved form" },
  { key: "account_mob", dimension: "Financial Access", status: "Formula verified; required upstream source inputs are absent from approved form" },
  { key: "fin2", dimension: "Financial Access", status: "Question in form; scorer mapping not wired" },
  { key: "anydigpayment", dimension: "Digital Financial Usage", status: "Formula recovered; complete source questions/input fields are unavailable" },
  { key: "pay_utilities", dimension: "Digital Financial Usage", status: "Formula recovered; complete source questions/input fields are unavailable" },
  { key: "receive_wages", dimension: "Digital Financial Usage", status: "BLOCKED: upstream ts_wg_* macro definitions unresolved" },
  { key: "receive_transfers", dimension: "Digital Financial Usage", status: "BLOCKED: upstream ts_gt_* macro definitions unresolved" },
  { key: "domestic_remittances", dimension: "Digital Financial Usage", status: "Formula recovered; complete source questions/input fields are unavailable" },
  { key: "con18", dimension: "Digital Safety", status: "Question in form; scorer mapping not wired" },
  { key: "con19", dimension: "Digital Safety", status: "Question in form; scorer mapping not wired" },
  { key: "con21", dimension: "Digital Safety", status: "Question in form; scorer mapping not wired" },
  { key: "con23", dimension: "Digital Safety", status: "Question in form; scorer mapping not wired" },
  { key: "saved", dimension: "Financial Resilience", status: "Formula verified; required source questions are absent from approved form" },
  { key: "fin24a", dimension: "Financial Resilience", status: "Question in form; scorer mapping not wired" },
  { key: "fin24b", dimension: "Financial Resilience", status: "Question in form; scorer mapping not wired" },
] as const;

export const RESPONSE_STATES = [
  { value: "MISSING", label: "Missing / no response recorded" },
  { value: "NOT_ASKED", label: "Not asked" },
  { value: "NOT_APPLICABLE", label: "Not applicable" },
] as const;

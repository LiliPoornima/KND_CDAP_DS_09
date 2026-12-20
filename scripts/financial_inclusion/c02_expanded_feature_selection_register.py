from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

RAW_FILE = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
OUT_DIR = ROOT / "outputs/financial_inclusion/reports/05_conditional_feature_expansion"

df = pd.read_csv(RAW_FILE, low_memory=False)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Proposed candidates for C02 feature-selection review.
# These are recommendations for review, not final approvals.
# ------------------------------------------------------------

CANDIDATES = [
    # CONNECTIVITY
    ("con1", "Connectivity", "Core candidate", "Mobile phone ownership/access."),
    ("internet_use", "Connectivity", "Core candidate", "Internet use/access."),
    ("con9", "Connectivity", "Additional candidate", "Smartphone versus basic phone capability."),
    ("con10", "Connectivity", "Conditional candidate", "WhatsApp capability on a basic phone."),
    ("con11", "Connectivity", "Additional candidate", "SIM registration in respondent's name."),
    ("con12", "Connectivity", "Additional candidate", "Mobile phone use frequency."),
    ("con14", "Connectivity", "Conditional candidate", "Ability to read a text message."),
    ("con15", "Connectivity", "Conditional candidate", "Ability to understand written text messages."),
    ("con16", "Connectivity", "Conditional candidate", "Ability to send text messages."),

    # FINANCIAL ACCESS
    ("account_fin", "Financial Access", "Core candidate", "Bank or similar financial institution account."),
    ("account_mob", "Financial Access", "Core candidate", "Mobile money account."),
    ("account", "Financial Access", "Core candidate", "Existing combined account indicator; definition and construction need verification."),
    ("dig_account", "Financial Access", "Additional candidate", "Digital account indicator; verify its construction."),
    ("fin11_0", "Financial Access", "Additional candidate", "Prepaid card access."),
    ("fin11_1", "Financial Access", "Contextual candidate", "Previous bank account ownership."),
    ("fin11_2", "Financial Access", "Additional candidate", "Ability to use a bank account without help."),
    ("fin16", "Financial Access", "Contextual candidate", "Previous mobile money account ownership."),

    # DIGITAL FINANCIAL USAGE
    ("anydigpayment", "Digital Financial Usage", "Core candidate", "Made or received a digital payment."),
    ("merchantpay_dig", "Digital Financial Usage", "Core candidate", "Digital merchant payment activity."),
    ("fin13a", "Digital Financial Usage", "Conditional candidate", "Frequency of money deposited into mobile money accounts."),
    ("fin13b", "Digital Financial Usage", "Conditional candidate", "Frequency of money sent from mobile money accounts."),
    ("fin13c", "Digital Financial Usage", "Conditional candidate", "Frequency of money received into mobile money accounts."),
    ("fin15", "Digital Financial Usage", "Conditional candidate", "Use of an agent or another person to make mobile money payments."),
    ("fin25e1", "Digital Financial Usage", "Conditional candidate", "Digital payment for household cleaning supplies."),
    ("fin25e2", "Digital Financial Usage", "Core candidate", "Digital in-store purchase payment."),
    ("fin25e3", "Digital Financial Usage", "Conditional candidate", "Frequency of digital in-store merchant payments."),
    ("fin25e4", "Digital Financial Usage", "Contextual candidate", "Reason for using cash instead of digital in-store payments."),
    ("fin26a", "Digital Financial Usage", "Core candidate", "Digital bill payment."),
    ("fin26b", "Digital Financial Usage", "Core candidate", "Online purchase activity."),
    ("fin28", "Digital Financial Usage", "Conditional candidate", "Digital domestic remittance sending."),
    ("fin29", "Digital Financial Usage", "Conditional candidate", "Digital domestic remittance receiving."),
    ("fin31a", "Digital Financial Usage", "Conditional candidate", "Utility payment through a bank account."),
    ("fin31b", "Digital Financial Usage", "Conditional candidate", "Utility payment through a mobile phone."),
    ("fin34a", "Digital Financial Usage", "Conditional candidate", "Wage receipt into a bank account."),
    ("fin34b", "Digital Financial Usage", "Conditional candidate", "Wage receipt through a mobile phone."),

    # DIGITAL SAFETY
    ("con18", "Digital Safety", "Core candidate", "Phone PIN, password or fingerprint lock."),
    ("con19", "Digital Safety", "Conditional candidate", "Ability to change phone security settings without help."),
    ("con21", "Digital Safety", "Additional candidate", "Exposure to scam calls or messages."),
    ("con22", "Digital Safety", "Conditional candidate", "Sending money to an unknown scammer."),
    ("con23", "Digital Safety", "Additional candidate", "Exposure to unwanted or offensive messages/media."),
    ("fin13f_1", "Digital Safety", "Conditional candidate", "Receiving money back after sending it to the wrong number."),

    # FINANCIAL RESILIENCE
    ("saved", "Financial Resilience", "Core candidate", "Saving behaviour."),
    ("fin17a", "Financial Resilience", "Additional candidate", "Saving at a bank or similar financial institution."),
    ("fin17b", "Financial Resilience", "Additional candidate", "Saving through a mobile money account."),
    ("fin17c", "Financial Resilience", "Additional candidate", "Saving through a savings group or club."),
    ("fin17d", "Financial Resilience", "Additional candidate", "Saving for old age."),
    ("fin17e", "Financial Resilience", "Additional candidate", "Receiving interest on account savings."),
    ("fin17f", "Financial Resilience", "Additional candidate", "Formal saving for old age."),
    ("fin18", "Financial Resilience", "Conditional candidate", "Other saving activity."),
    ("fin19", "Financial Resilience", "Additional candidate", "Regular insurance payments."),
    ("fin24", "Financial Resilience", "Core candidate", "Main source of emergency funds."),
    ("fin24a", "Financial Resilience", "Core candidate", "Difficulty raising emergency funds."),
    ("fin24b", "Financial Resilience", "Core candidate", "Household expense coverage after loss of main income."),

    # RESERVED FOR CONTEXTUAL ANALYSIS
    ("fin20", "Reserved", "Reserved", "Applied for a loan using a mobile phone; overlaps with lending behaviour."),
    ("fin21", "Reserved", "Reserved", "Received a loan applied for using a mobile phone."),
    ("fin22a", "Reserved", "Reserved", "Formal borrowing source."),
    ("fin22b", "Reserved", "Reserved", "Borrowing from other financial sources."),
    ("fin22g", "Reserved", "Reserved", "Credit card usage."),
    ("fin23", "Reserved", "Reserved", "Borrowed money for any reason."),
    ("fin46", "Reserved", "Reserved", "Foundational ID ownership; possible access-barrier context."),
    ("fin47", "Reserved", "Reserved", "Misuse of foundational ID."),
    ("fin50", "Reserved", "Reserved", "Online digital ID ownership."),
    ("fin51", "Reserved", "Reserved", "Online digital ID use for identity confirmation.")
]

# ------------------------------------------------------------
# Build register using raw dataset values.
# ------------------------------------------------------------

rows = []

for variable, dimension, initial_role, relevance in CANDIDATES:

    if variable not in df.columns:
        rows.append({
            "variable": variable,
            "proposed_dimension": dimension,
            "initial_recommendation": initial_role,
            "financial_inclusion_relevance": relevance,
            "present_in_raw_dataset": False,
            "non_missing_count": None,
            "missing_percent": None,
            "observed_values": "",
            "codebook_verified": "PENDING",
            "routing_verified": "PENDING",
            "redundancy_review": "PENDING",
            "final_decision": "PENDING_REVIEW"
        })
        continue

    series = df[variable]

    rows.append({
        "variable": variable,
        "proposed_dimension": dimension,
        "initial_recommendation": initial_role,
        "financial_inclusion_relevance": relevance,
        "present_in_raw_dataset": True,
        "non_missing_count": int(series.notna().sum()),
        "missing_percent": round(series.isna().mean() * 100, 3),
        "observed_values": " | ".join(
            map(str, sorted(series.dropna().unique().tolist(), key=str))
        ),
        "codebook_verified": "PENDING",
        "routing_verified": "PENDING",
        "redundancy_review": "PENDING",
        "final_decision": "PENDING_REVIEW"
    })

register = pd.DataFrame(rows)

register.to_csv(
    OUT_DIR / "18_expanded_feature_selection_register.csv",
    index=False
)

# ------------------------------------------------------------
# Create separate reserved-variable register.
# ------------------------------------------------------------

reserved = register[register["proposed_dimension"] == "Reserved"].copy()

reserved.to_csv(
    OUT_DIR / "19_reserved_contextual_variables.csv",
    index=False
)

# ------------------------------------------------------------
# Dimension-level candidate summary.
# ------------------------------------------------------------

summary = (
    register[register["proposed_dimension"] != "Reserved"]
    .groupby("proposed_dimension")
    .agg(
        candidate_count=("variable", "count"),
        available_count=("present_in_raw_dataset", "sum")
    )
    .reset_index()
)

summary.to_csv(
    OUT_DIR / "20_expanded_dimension_candidate_summary.csv",
    index=False
)

print("\nEXPANDED FEATURE REGISTER CREATED")
print(register.groupby("proposed_dimension").size())
print("\nCreated:")
print("18_expanded_feature_selection_register.csv")
print("19_reserved_contextual_variables.csv")
print("20_expanded_dimension_candidate_summary.csv")

print("\nThis is a proposed register only.")
print("No features have been finally approved.")
print("No scores or models have been created.")
print("No existing baseline files have been changed.")

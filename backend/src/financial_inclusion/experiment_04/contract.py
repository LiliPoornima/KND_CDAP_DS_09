"""Findex 2025. Each option contains its label, response state and proposed value."""
import pandas as pd


def options(labels, values, unknown=None, start=1):
    result = {i: [label, "valid" if value is not None else "not_applicable", value]
              for i, (label, value) in enumerate(zip(labels.split("|"), values, strict=True), start)}
    if unknown:
        result[unknown] = ["Don't know", "unknown", None]
        result[unknown + 1] = ["Prefer not to answer", "refused", None]
    return result


def activity(absence, remittance=False):
    result = options("Via account|Other method|" + absence if remittance else
                     "Via account|Cash only|Other method|" + absence,
                     [1, 0, None] if remittance else [1, 0, 0, None])
    result[len(result)+1] = ["Don't know or prefer not to answer", "unknown_or_refused", None]
    return result


binary = options("No|Yes", [0, 1], start=0)
phone = {"con1": [1]}
fields = {}


def add(name, dimension, page, definition, question, answers, when=None, zero_if=None, role="indicator"):
    fields[name] = dict(dimension=dimension, page=page, definition=definition,
                        question=question, options=answers, show_if=when or {},
                        structural_zero_if=zero_if or {}, role=role,
                        missing="Incomplete if shown. Otherwise skip subject to parent rules.")


C, A, U, S, R = ("Digital Connectivity", "Financial Access", "Digital Financial Usage",
                 "Digital Safety", "Financial Resilience")
add("con1", C, 22, "Personal mobile phone", "Do you have your own mobile phone for personal calls?",
    options("Yes|No", [1, 0], 3), role="requires_yes")
add("internet_use", C, 22, "Internet use (codebook alias internet)",
    "Have you used the internet in the last three months?", binary)
add("con9", C, 25, "Main phone type", "What type of phone do you mainly use?",
    options("Smartphone|Basic text phone", [1, 0], 8), phone)
add("con12", C, 25, "Mobile use frequency", "How often do you use your mobile phone?",
    {**options("Daily|Weekly|Monthly|Less than monthly", [1, .75, .5, .25]),
     **options("Never", [0], 8, start=7)}, phone)
add("account", A, 3, "Any account", "Do you have a financial institution or mobile money account?", binary)
add("fin2", A, 5, "ATM/debit card ownership", "Do you have an ATM or debit card?",
    options("Yes|No", [1, 0], 3))
add("merchantpay_dig", U, 5, "Digital merchant payment",
    "In the past year, did you pay for a purchase in store or online by card or mobile phone?", binary)
add("pay_utilities", U, 5, "Utility payment method", "How did you pay utility bills in the past year?",
    activity("No utility payments"))
add("receive_wages", U, 4, "Wage receipt method", "How did you receive wages in the past year?",
    activity("No wages"))
add("receive_transfers", U, 4, "Government transfer method",
    "How did you receive government transfers in the past year?", activity("No transfers"))
add("domestic_remittances", U, 5, "Domestic remittance method",
    "How did you send or receive domestic remittances in the past year?", activity("None", True))
add("con18", S, 26, "Phone lock", "Do you lock your phone with a PIN, password or fingerprint?",
    options("Yes|No", [1, 0], 8), phone)
add("con19", S, 26, "Independent lock change", "Can you change your phone PIN or password without help?",
    options("Yes|No", [1, 0], 8), {**phone, "con18": [1]}, {"con18": [2]})
add("saved", R, 4, "Past-year saving", "Did you save or set aside any money in the past year?", binary)
add("fin24", R, 14, "Main emergency funds source within 30 days",
    "What would be your main source of emergency money within 30 days?",
    options("Savings|Family or friends|Work|Bank, employer or private loan|Asset sale|Other|Cannot raise funds",
            [1]*6 + [0], 8), role="routing_only")
add("fin24a", R, 14, "Emergency funds difficulty",
    "How difficult would it be to raise that money within 30 days?",
    options("Very difficult|Somewhat difficult|Not difficult at all", [.25, .5, 1], 4),
    {"fin24": list(range(1, 7))}, {"fin24": [7]})
add("fin24b", R, 14, "Household income loss buffer",
    "How long could your household cover expenses if its main income stopped?",
    options("Under two weeks|About one month|About two months|Over two months", [0, 1/3, 2/3, 1], 5))


def matches(frame, rules):
    mask = pd.Series(True, index=frame.index)
    for key, codes in rules.items():
        mask &= frame[key].isin(codes)
    return mask


def states(frame):
    frame = frame.reindex(columns=list(fields))
    result = pd.DataFrame(index=frame.index)
    for key, spec in fields.items():
        x = frame[key]
        shown = matches(frame, spec["show_if"])
        state = x.map({i: opt[1] for i, opt in spec["options"].items()}).fillna("invalid")
        state[x.isna()] = "missing"
        hidden = ~shown & x.isna()
        state[hidden] = "structural_skip"
        for parent in spec["show_if"]:
            state[hidden & ~result[parent].isin(["valid", "structural_skip"])] = "parent_unresolved"
        if spec["structural_zero_if"]:
            implied = hidden & matches(frame, spec["structural_zero_if"])
            for parent in spec["structural_zero_if"]:
                implied &= result[parent].eq("valid")
            state[implied] = "structural_zero"
        state[~shown & x.notna()] = "route_conflict"
        result[key] = state
    result.loc[frame.account.eq(0) & frame.fin2.eq(1), "fin2"] = "confirm_account"
    return result

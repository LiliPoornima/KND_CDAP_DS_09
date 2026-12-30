"""Voluntary support based on reported responses, never on demographics or profile labels."""
from .contract import A, C, R, S, U, fields


def recommend(answers, assessment):
    actions = []
    states = assessment["states"]

    def add(rule, dimension, keys, action):
        detail = assessment["dimensions"].get(dimension)
        reasons = []
        for key in keys:
            spec = fields[key]
            label = spec["options"][answers[key]][0]
            reasons.append(f"{spec['definition']} — {label}")
        actions.append(dict(rule=rule, dimension=dimension, fields=keys, reasons=reasons,
                            gap_points=detail["gap"] if detail else None, action=action))

    def matches(key, *codes):
        return states[key] == "valid" and answers[key] in codes

    if matches("con1", 2):
        add("assisted", C, ["con1"], "Offer branch or assisted service without requiring a mobile phone.")
    else:
        limited = [k for k, codes in (("internet_use", [0]), ("con9", [2]), ("con12", [3,4,7]))
                   if matches(k, *codes)]
        if limited:
            add("channels", C, limited, "Discuss branch service and low-bandwidth options that work on the available device.")

    if matches("account", 0):
        add("account_options", A, ["account"],
            "Compare account options, fees and assisted onboarding if the applicant is interested.")
    elif matches("account", 1) and matches("fin2", 2):
        add("access_preferences", A, ["account", "fin2"],
            "Ask whether existing account channels meet the applicant’s needs. Explain card-free alternatives.")

    activities = [k for k in ("pay_utilities", "receive_wages", "receive_transfers", "domestic_remittances")
                  if matches(k, 2, 3)]
    if activities:
        names = ", ".join(fields[k]["definition"].lower() for k in activities)
        add("payment_choices", U, activities,
            f"Discuss optional account-based alternatives for {names}. Keep cash or assisted options available.")
    elif matches("merchantpay_dig", 0):
        add("merchant_choices", U, ["merchantpay_dig"],
            "Ask whether digital purchases would be useful before offering a demonstration. Cash remains an option.")

    if matches("con18", 2):
        add("phone_lock", S, ["con18"],
            "Offer a private walkthrough of screen lock settings. Let the applicant enter any PIN privately.")
    elif matches("con19", 2):
        add("change_lock", S, ["con19"],
            "Explain how to change a phone lock using a demonstration device. Never request a password or PIN.")

    needs = [k for k, codes in (("saved", [0]), ("fin24", [7]), ("fin24a", [1,2]), ("fin24b", [1,2]))
             if matches(k, *codes)]
    if needs:
        add("emergency_planning", R, needs,
            "Offer a voluntary budgeting session or a referral for emergency support and savings guidance.")

    priority = assessment["top_gaps"]
    actions.sort(key=lambda a: priority.index(a["dimension"]) if a["dimension"] in priority else len(priority))
    return actions

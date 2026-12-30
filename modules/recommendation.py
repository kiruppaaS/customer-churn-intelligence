def generate_recommendations(row, explanation=None):
    """Simple transparent rules; adapt rules to the sector's real column names."""
    values = row.iloc[0].to_dict()
    recs = []

    active = values.get("IsActiveMember", values.get("is_active_member"))
    if str(active).strip().lower() in {"0", "false", "no"}:
        recs.append("Send a consent-based re-engagement message and offer help using digital banking.")
    products = values.get("NumOfProducts", values.get("number_of_products"))
    try:
        if float(products) <= 1:
            recs.append("Review whether a relevant additional banking service would meet the customer's needs.")
    except (TypeError, ValueError):
        pass
    complaints = values.get("Complaints", values.get("complaint_count"))
    try:
        if float(complaints) > 0:
            recs.append("Prioritize unresolved complaints and assign a customer-support follow-up.")
    except (TypeError, ValueError):
        pass
    charges = values.get("ServiceCharges", values.get("service_charges"))
    try:
        if float(charges) > 0:
            recs.append("Review the customer's fee plan and explain lower-cost eligible options.")
    except (TypeError, ValueError):
        pass

    if not recs:
        recs.append("Have a relationship manager review the customer's recent engagement and contact preferences.")
    return recs

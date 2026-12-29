"""Component 1: credit risk for thin-file borrowers (Home Credit 2024 data)."""

import streamlit as st

from frontend.components.credit_risk_assessment import render_credit_risk_assessment

st.set_page_config(page_title="Credit Risk", page_icon="🛡️", layout="wide")

render_credit_risk_assessment()

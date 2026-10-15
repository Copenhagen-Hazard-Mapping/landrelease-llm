# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The two-page app (P5b, Gate 1 package D, owner, 2026-10-15), started with `scripts/run_app.sh`: Ask, the answer
interface `app.py` unchanged and the default page, and Extraction, `extraction_page.py`. Paths are relative to this
file; each page keeps its own refusals.

The centered layout is set on every run, before the page: Streamlit 1.65 keeps the previous layout for a
`set_page_config` without one, as `app.py`'s, so without it Ask would stay wide after Extraction (owner, 2026-10-15).
"""

import streamlit as st

st.set_page_config(layout="centered")
st.navigation([st.Page("app.py", title="Ask", default=True), st.Page("extraction_page.py", title="Extraction")]).run()

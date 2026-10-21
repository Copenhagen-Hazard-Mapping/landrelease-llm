# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Handover to LandRelease (P6): layers written as files into a LandRelease workspace, never imported by it.

`aoav` reads one complete extraction run and the corpus it read, and writes the AOAV point layers (`aoav.py`); the
writer (`geojson.py`) renames into place, so a failed export leaves no partial layer.
"""

"""Ethics, responsible use and limitations."""
import streamlit as st

import ui

s = ui.require_artifacts()
m = s.manifest()

ui.header(
    "Ethics, responsible use and limitations",
    "The system makes judgements about people, so its design keeps tutors in the decision "
    "loop, avoids labelling learners, and reports where it may work less well.")

st.markdown("## How the dashboard is designed to be used")
st.markdown(
    "<ol class='pl-steps'>"
    "<li>A highlighted learner is a <b>prompt for supportive contact</b>, never an automated "
    "decision, grade or sanction (Tzimas and Demetriadis, 2021).</li>"
    "<li>The tutor sees <b>why</b> a learner was highlighted, in plain language faithful to the "
    "model, and decides whether to act (Khosravi et al., 2022).</li>"
    "<li>Suggestions are framed as support levels and actions, not risk labels; learner codes "
    "are pseudonyms and demographic data is not shown in the tutor workspace.</li>"
    "<li>Performance is audited across gender, age band, deprivation and disability "
    "(Baker and Hawn, 2022), and results are reported even when unfavourable.</li>"
    "</ol>", unsafe_allow_html=True)

st.markdown("## Data protection")
st.markdown("The data is public, anonymised secondary data released under a CC-BY licence. No "
            "attempt is made to re-identify individuals, and the raw data is obtained from the "
            "original source rather than redistributed. Evaluation responses are stored locally "
            "under participant codes, with informed consent and the right to withdraw. Data "
            "analysis begins only after university ethics approval.")

st.markdown("## Limitations")
st.markdown(
    "- **Coarse timestamps.** The data records daily totals, so the order of activities within a "
    "day is assumed; its effect is tested in the ordering sensitivity analysis.\n"
    "- **State labels.** HMM states summarise click patterns; naming them does not establish "
    "the learner's motivation or cognitive state.\n"
    "- **Model choice.** The number of states is chosen with BIC and an interpretability rule; "
    "estimation can reach local optima, mitigated by several random starts.\n"
    "- **Generalisation.** Temporal validation (2013 to 2014) is stricter than random splits, "
    "but results come from one institution and one dataset; transfer to campus-based courses "
    "is untested.\n"
    "- **Fairness.** Equal error rates across groups do not guarantee equal benefit from "
    "interventions, and mitigation algorithms are not a guaranteed remedy (Deho et al., 2022).\n"
    "- **Interventions.** Generic nudges often show minimal effects at scale (Kizilcec et al., "
    "2020); the dashboard aims to inform tailored tutor contact rather than automate it.")

if m["data_source"].startswith("Demonstration"):
    ui.note("The current results are from synthetic demonstration data and must not be "
            "reported as findings.", "caution")

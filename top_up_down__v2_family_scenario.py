import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="miRNA Predictor — v2 Family+Scenario", page_icon="🧬", layout="wide")
st.title("🧬 miRNA Upregulation Predictor — v2 Family + Scenario")
st.caption("Random Forest · OHE · Features: miRNA group, parasite, organism, cell type, time, scenario, family_name · OOB evaluation")

ORGANISM_PREFIX = {"Human": "hsa-", "Mouse": "mmu-"}
MODEL_FILE = "Mir_v2_family_scenario_model.pkl"

@st.cache_resource
def load_model():
    with open(MODEL_FILE, 'rb') as f:
        return joblib.load(f)

if not os.path.exists(MODEL_FILE):
    st.error(f"Model file `{MODEL_FILE}` not found. Place it in the same directory as this script.")
    st.stop()

bundle       = load_model()
model        = bundle['model']
mirna_lookup = bundle['mirna_lookup']
options      = bundle.get('options', {})
oob_score    = bundle.get('oob_score', None)

if oob_score:
    st.markdown("#### Model Performance")
    st.metric("OOB Accuracy", f"{oob_score:.3f}")
    st.divider()

def build_input_row(mirna_group, family_name_val, parasite, organism, cell_type, time_val):
    fam = family_name_val
    if not fam or fam in ('unknown_family', 'not_found'):
        fam = 'unknown_family'
    return pd.DataFrame([{
        'microrna_group_simplified': mirna_group,
        'parasite':                  parasite,
        'organism':                  organism,
        'cell type':                 cell_type,
        'time':                      int(time_val),
        'scenario':                  f"{parasite.strip()}_{cell_type.strip()}",
        'family_name':               fam,
    }])

st.subheader("📊 Top miRNAs Predicted Up or Down Under Your Conditions")
st.caption("Scores every miRNA in the database that matches the selected organism.")

col_a, col_b = st.columns(2)
rl_parasite = col_a.selectbox("Parasite",
    options.get('parasite', ["L.major", "L.donovani", "L.amazonensis", "L. donovani"]))
rl_organism = col_b.selectbox("Organism",
    options.get('organism', ["Human", "Mouse"]))
rl_cell     = col_a.selectbox("Cell type",
    options.get('cell_type', ["PBMC", "THP-1", "BMDM (BALB/c females)", "RAW 264.7",
                               "Blood serum + liver (BALB/c )"]))
rl_time     = col_b.number_input("Time (hours post-infection)", min_value=1, value=24)
rl_top_n    = st.slider("Number of miRNAs to show per direction", 5, 30, 10)

if st.button("🔍 Rank All miRNAs", type="primary"):
    prefix = ORGANISM_PREFIX.get(rl_organism, "")

    filtered = {
        name: entry
        for name, entry in mirna_lookup.items()
        if not prefix or name.lower().startswith(prefix.lower())
    }

    if not filtered:
        st.warning(f"No `{prefix}` miRNAs found in the database for organism **{rl_organism}**.")
        st.stop()

    rows = []
    for mirna_name, entry in filtered.items():
        mirna_group = entry.get('microrna_group_simplified', mirna_name)
        family      = entry.get('family_name', None)
        input_df    = build_input_row(mirna_group, family, rl_parasite, rl_organism, rl_cell, rl_time)
        proba       = model.predict_proba(input_df)[0][1]

        fam_display = family if (family and family not in ('unknown_family', 'not_found')) else "Unknown"

        rows.append({
            "miRNA":          mirna_name,
            "Family":         fam_display,
            "Parasite":       rl_parasite,
            "Cell Type":      rl_cell,
            "Time (h)":       int(rl_time),
            "Direction":      "⬆️ Up" if proba >= 0.5 else "⬇️ Down",
            "P(up)":          proba,
            "Confidence (%)": round(max(proba, 1 - proba) * 100, 1),
        })

    df_all = pd.DataFrame(rows)

    top_up = (df_all[df_all["P(up)"] >= 0.5]
              .sort_values("P(up)", ascending=False)
              .head(rl_top_n).reset_index(drop=True))
    top_up.index += 1

    top_down = (df_all[df_all["P(up)"] < 0.5]
                .sort_values("P(up)", ascending=True)
                .head(rl_top_n).reset_index(drop=True))
    top_down.index += 1

    DISPLAY_COLS = ["miRNA", "Family", "Parasite", "Cell Type", "Time (h)", "Confidence (%)"]

    st.markdown(f"**Conditions:** {rl_parasite} · {rl_organism} · {rl_cell} · {rl_time}h")
    st.markdown(f"Scored **{len(df_all)} `{prefix}` miRNAs** — showing top {rl_top_n} per direction.")
    st.divider()

    col_up, col_down = st.columns(2)
    with col_up:
        st.markdown("### ⬆️ Top Upregulated")
        if top_up.empty:
            st.info("No miRNAs predicted as upregulated.")
        else:
            st.dataframe(top_up[DISPLAY_COLS], use_container_width=True)
    with col_down:
        st.markdown("### ⬇️ Top Downregulated")
        if top_down.empty:
            st.info("No miRNAs predicted as downregulated.")
        else:
            st.dataframe(top_down[DISPLAY_COLS], use_container_width=True)

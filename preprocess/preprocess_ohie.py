"""
Preprocess OHIE dataset for CATE experiments.

Aligns with:
- Paper 1 (Sun et al., Treatment Allocation under Uncertain Costs, Section 6.1)
- Paper 3 (Sun, EWM with Constraints, Section 4.3)

Output: processed/ohie/
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "OHIE_Public_Use_Files" / "OHIE_Data"
OUT_DIR = PROJECT_ROOT / "processed" / "ohie"
SEED = 42

# ---------------------------------------------------------------------------
# Feature sets (Paper 1 Table 3)
# ---------------------------------------------------------------------------

# All Table 3 variables used for instrumental forest / ignore_cost / direct_ratio.
# These are the column names *after* encoding (as they appear in the output CSV).
IF_FEATURES = [
    # Lottery list (descriptive)
    "numhh", "birthyear", "have_phone", "english", "female",
    "first_day", "last_day", "pobox", "self_signup", "zip_msa",
    # Government assistance (stateprograms)
    "snap_ever", "snap_tot_hh", "tanf_ever", "tanf_tot_hh",
    # ED visit history (ed)
    "any_visit_pre_ed", "any_hosp_pre_ed", "any_out_pre_ed",
    "any_on_pre_ed", "any_off_pre_ed",
    "num_edcnnp_pre_ed", "num_edcnpa_pre_ed", "num_epct_pre_ed",
    "num_ne_pre_ed", "num_unclas_pre_ed",
    "any_acsc_pre_ed", "any_chron_pre_ed", "any_inj_pre_ed",
    "any_skin_pre_ed", "any_abdo_pre_ed", "any_back_pre_ed",
    "any_heart_pre_ed", "any_head_pre_ed", "any_depres_pre_ed",
    "any_psysub_pre_ed",
    "charg_tot_pre_ed", "ed_charg_tot_pre_ed",
    "any_hiun_pre_ed", "any_loun_pre_ed",
    # Baseline survey (survey0m)
    "need_med_0m", "need_rx_0m", "rx_num_mod_0m", "rx_any_0m",
    "need_dent_0m", "doc_any_0m", "doc_num_mod_0m",
    "er_any_0m", "er_num_mod_0m", "er_noner_0m",
    "reason_er_need_0m", "reason_er_closed_0m", "reason_er_apt_0m",
    "reason_er_doc_0m", "reason_er_copay_0m", "reason_er_go_0m",
    "reason_er_other_0m", "reason_er_rx_0m", "reason_er_dont_0m",
    "hosp_any_0m", "hosp_num_mod_0m", "total_hosp_0m",
    "dia_dx_0m", "ast_dx_0m", "hbp_dx_0m", "emp_dx_0m", "chf_dx_0m",
    "dep_dx_0m",
    "female_0m", "employ_0m", "employ_det_0m", "hhinc_cat_0m",
    "employ_hrs_0m", "edu_0m", "living_arrange_0m",
    "hhsize_0m", "hhinc_pctfpl", "num19_0m",
    # Inperson (used as fallback for demographics already)
    # age_inp, edu_inp, etc. are already covered by survey0m equivalents
]

# Subset marked "Included in parametric: Yes" in Table 3.
LINEAR_FEATURES = [
    "birthyear", "snap_tot_hh",
    "charg_tot_pre_ed", "ed_charg_tot_pre_ed",
    "rx_num_mod_0m", "rx_any_0m", "need_dent_0m", "doc_num_mod_0m",
    "total_hosp_0m", "dep_dx_0m",
    "employ_det_0m", "hhinc_cat_0m", "employ_hrs_0m",
    "edu_0m", "living_arrange_0m",
    "hhsize_0m", "hhinc_pctfpl", "num19_0m",
]

# Features used by Paper 3 (minimal)
PAPER3_FEATURES = ["income_pctfpl", "X3_children"]


def load_and_merge():
    """Read all .dta files and merge on person_id."""
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            "Could not find OHIE raw data under the project root. "
            "Expected directory: "
            f"{DATA_DIR.relative_to(PROJECT_ROOT).as_posix()}"
        )

    print("Loading .dta files...")
    descriptive = pd.read_stata(DATA_DIR / "oregonhie_descriptive_vars.dta")
    survey0m = pd.read_stata(DATA_DIR / "oregonhie_survey0m_vars.dta")
    survey12m = pd.read_stata(DATA_DIR / "oregonhie_survey12m_vars.dta")
    inperson = pd.read_stata(DATA_DIR / "oregonhie_inperson_vars.dta")
    ed = pd.read_stata(DATA_DIR / "oregonhie_ed_vars.dta")
    stateprog = pd.read_stata(DATA_DIR / "oregonhie_stateprograms_vars.dta")

    print(f"  descriptive: {len(descriptive)}")
    print(f"  survey0m: {len(survey0m)}")
    print(f"  survey12m: {len(survey12m)}")
    print(f"  inperson: {len(inperson)}")
    print(f"  ed: {len(ed)}")
    print(f"  stateprog: {len(stateprog)}")

    # Start with descriptive (has treatment, household_id)
    df = descriptive[["person_id", "household_id", "treatment", "numhh_list",
                      "birthyear_list", "female_list", "english_list",
                      "first_day_list", "have_phone_list", "pobox_list",
                      "self_list", "week_list", "zip_msa_list",
                      "last_day_list"]].copy()

    # Merge survey0m (baseline: income, pre-treatment utilization)
    s0m_cols = ["person_id", "sample_0m", "hhinc_pctfpl_0m",
                "rx_num_mod_0m", "doc_num_mod_0m", "er_num_mod_0m",
                "hosp_num_mod_0m", "health_gen_0m", "health_gen_bin_0m",
                "dep_dx_0m",
                # --- NEW: additional Table 3 variables from survey0m ---
                "need_med_0m", "need_rx_0m", "rx_any_0m",
                "need_dent_0m", "doc_any_0m", "er_any_0m", "er_noner_0m",
                "hosp_any_0m", "total_hosp_0m",
                "dia_dx_0m", "ast_dx_0m", "hbp_dx_0m", "emp_dx_0m", "chf_dx_0m",
                "female_0m", "employ_0m", "employ_det_0m",
                "hhinc_cat_0m", "employ_hrs_0m",
                "edu_0m", "living_arrange_0m",
                "hhsize_0m", "num19_0m",
                # Reason for ER variables
                "reason_er_need_0m", "reason_er_closed_0m",
                "reason_er_apt_0m", "reason_er_doc_0m",
                "reason_er_copay_0m", "reason_er_go_0m",
                "reason_er_other_0m", "reason_er_rx_0m",
                "reason_er_dont_0m",
                ]
    # Only include columns that exist
    s0m_cols = [c for c in s0m_cols if c in survey0m.columns]
    df = df.merge(survey0m[s0m_cols], on="person_id", how="left")

    # Merge survey12m (outcomes: health, utilization, weights)
    s12m_cols = ["person_id", "sample_12m", "sample_12m_resp", "returned_12m",
                 "weight_12m", "weight_intensive_12m", "weight_newlottery_12m",
                 "rx_num_mod_12m", "doc_num_mod_12m", "er_num_mod_12m",
                 "hosp_num_mod_12m", "health_gen_12m", "health_gen_bin_12m",
                 "dep_dx_12m", "hhinc_pctfpl_12m"]
    s12m_cols = [c for c in s12m_cols if c in survey12m.columns]
    df = df.merge(survey12m[s12m_cols], on="person_id", how="left")

    # Merge inperson (clinical outcomes, detailed covariates)
    inp_cols = ["person_id", "sample_resp_inp", "weight_total_inp",
                "gender_inp", "age_inp",
                "ast_dx_pre_lottery_inp", "dia_dx_pre_lottery_inp",
                "hbp_dx_pre_lottery_inp", "chl_dx_pre_lottery_inp",
                "dep_dx_pre_lottery_inp",
                "phqtot_inp", "pcs8_score_inp", "mcs8_score_inp",
                "rx_num_mod_inp", "doc_num_incl_probe_inp",
                "ed_num_incl_probe_inp", "hosp_num_incl_probe_inp",
                "edu_inp", "hispanic_inp", "race_white_inp",
                "race_black_inp", "race_nwother_inp",
                "owe_inp", "borrow_inp", "catastrophic_exp_inp"]
    inp_cols = [c for c in inp_cols if c in inperson.columns]
    df = df.merge(inperson[inp_cols], on="person_id", how="left")

    # Merge ED (ED utilization and charges) — all Table 3 ED variables
    ed_cols = ["person_id",
               "any_visit_pre_ed", "any_visit_ed",
               "num_visit_pre_cens_ed", "num_visit_cens_ed",
               "any_hosp_pre_ed", "any_out_pre_ed",
               "any_on_pre_ed", "any_off_pre_ed",
               "num_edcnnp_pre_ed", "num_edcnpa_pre_ed",
               "num_epct_pre_ed", "num_ne_pre_ed", "num_unclas_pre_ed",
               "any_acsc_pre_ed", "any_chron_pre_ed",
               "any_inj_pre_ed", "any_skin_pre_ed",
               "any_abdo_pre_ed", "any_back_pre_ed",
               "any_heart_pre_ed", "any_head_pre_ed",
               "any_depres_pre_ed", "any_psysub_pre_ed",
               "charg_tot_pre_ed", "charg_tot_ed",
               "ed_charg_tot_pre_ed", "ed_charg_tot_ed",
               "any_hiun_pre_ed", "any_loun_pre_ed"]
    ed_cols = [c for c in ed_cols if c in ed.columns]
    df = df.merge(ed[ed_cols], on="person_id", how="left")

    # Merge state programs (SNAP, TANF) — new Table 3 variables
    sp_cols = ["person_id", "ohp_all_ever_matchn_30sep2009",
               "ohp_all_ever_firstn_survey0m", "ohp_all_at_12m",
               "snap_ever_presurvey12m", "snap_tot_hh_presurvey12m",
               "tanf_ever_presurvey12m", "tanf_tot_hh_presurvey12m"]
    sp_cols = [c for c in sp_cols if c in stateprog.columns]
    df = df.merge(stateprog[sp_cols], on="person_id", how="left")

    print(f"Merged dataset: {len(df)} rows, {len(df.columns)} columns")
    return df


def encode_treatment(df):
    """Encode treatment variable."""
    df["treatment"] = (df["treatment"] == "Selected").astype(int)
    return df


def encode_outcomes(df):
    """Encode Y (self-reported health, binary)."""
    # Paper 1 & 3 both use: 1 = excellent/very good/good, 0 = poor/fair
    # health_gen_bin_12m already has this: "exc/vg/g" = 1, else 0
    df["Y_health_12m"] = (df["health_gen_bin_12m"] == "exc/vg/g").astype(int)

    # Baseline health
    df["Y_health_0m"] = (df["health_gen_bin_0m"] == "exc/vg/g").astype(int)

    # Alternative Y from inperson
    if "phqtot_inp" in df.columns:
        df["Y_depression_inp"] = (df["phqtot_inp"] >= 10).astype(float)  # PHQ-8 >= 10
    return df


def encode_costs(df):
    """Encode cost variables for Paper 1 and Paper 3.

    Paper 1: Ci(0) = 0, Ci(1) = utilization count for treated individuals.
    Paper 3: Ci(0) = 0, Ci(1) = Mi * Hi (enrollment * annualized spending).
    """
    W = df["treatment"]

    # Paper 1 cost variables (from survey12m)
    # Prescription drug count
    df["C_rx_12m"] = W * df["rx_num_mod_12m"].fillna(0)
    # Outpatient visit count
    df["C_doc_12m"] = W * df["doc_num_mod_12m"].fillna(0)

    # Also from inperson (for inperson sample)
    df["C_rx_inp"] = W * df["rx_num_mod_inp"].fillna(0)
    df["C_doc_inp"] = W * df["doc_num_incl_probe_inp"].fillna(0)

    # Paper 3 cost variable: Zi = Mi * Hi
    # Mi = Medicaid enrollment (ohp_all_ever_matchn_30sep2009)
    df["M_enrolled"] = (df["ohp_all_ever_matchn_30sep2009"] == "Enrolled").astype(float)

    # Hi = healthcare utilization components (from survey12m).
    # Sun (2026) follows the OHIE replication code and annualizes the 12m mail
    # survey utilization counts for doctor / ER / hospital visits by doubling
    # them, then applies MEPS-based unit costs to construct a spending estimate.
    rx_count = df["rx_num_mod_12m"].fillna(0)
    doc_count = df["doc_num_mod_12m"].fillna(0)
    er_count = df["er_num_mod_12m"].fillna(0)
    hosp_count = df["hosp_num_mod_12m"].fillna(0)
    doc_count_annual = 2.0 * doc_count
    er_count_annual = 2.0 * er_count
    hosp_count_annual = 2.0 * hosp_count

    # Store utilization counts for Paper 3 cost construction
    df["H_rx_count"] = rx_count
    df["H_doc_count"] = doc_count
    df["H_er_count"] = er_count
    df["H_hosp_count"] = hosp_count
    df["H_total_count"] = rx_count + doc_count + er_count + hosp_count
    df["H_doc_count_annual"] = doc_count_annual
    df["H_er_count_annual"] = er_count_annual
    df["H_hosp_count_annual"] = hosp_count_annual
    df["H_spend_12m"] = (
        312.0 * rx_count
        + 150.0 * doc_count_annual
        + 435.0 * er_count_annual
        + 7523.0 * hosp_count_annual
    )

    # Legacy count proxy retained for diagnostics.
    df["C_annual_count"] = df["M_enrolled"] * df["H_total_count"]
    # Main paper-3 cost: Zi = Mi * Hi, with Hi measured as spending.
    df["C_annual_spend"] = df["M_enrolled"] * df["H_spend_12m"]

    # ED charges (alternative cost)
    if "charg_tot_ed" in df.columns:
        df["C_ed_charges"] = W * df["charg_tot_ed"].fillna(0)

    return df


def encode_covariates(df):
    """Extract and encode covariate sets for Paper 1 and Paper 3.

    This encodes ALL Table 3 variables. NaN values are preserved (not imputed)
    so that feature-completeness filtering can later match the paper's sample.
    """
    # === Lottery list variables (descriptive) ===
    # numhh
    nhh_map = {
        "signed self up": 1,
        "signed self up + 1 additional person": 2,
        "signed self up + 2 additional people": 3,
    }
    df["numhh"] = df["numhh_list"].map(nhh_map).astype(float)

    # birthyear (numeric)
    df["birthyear"] = pd.to_numeric(df["birthyear_list"], errors="coerce")

    # have_phone
    df["have_phone"] = (df["have_phone_list"] == "Gave a phone number").astype(float)

    # english
    df["english"] = (df["english_list"] == "Requested English materials").astype(float)

    # female (lottery list version)
    female_map = {"Female": 1, "0: Male": 0, "1: Female": 1}
    df["female"] = df["female_list"].map(female_map).astype(float)

    # first_day
    df["first_day"] = (
        df["first_day_list"] == "Signed up for lottery list on first day"
    ).astype(float)

    # last_day
    df["last_day"] = (
        df["last_day_list"] == "Signed up for lottery list on last day"
    ).astype(float)

    # pobox
    df["pobox"] = (df["pobox_list"] == "Gave a PO Box").astype(float)

    # self_signup
    df["self_signup"] = (df["self_list"] == "Individual signed him or herself up").astype(float)

    # zip_msa
    df["zip_msa"] = (df["zip_msa_list"] == "Zip code is a metropolitan statistical area").astype(float)

    # === Government assistance (stateprograms) ===
    # Administrative data: NaN → 0 (no benefits)
    for col, out in [("snap_ever_presurvey12m", "snap_ever"),
                     ("tanf_ever_presurvey12m", "tanf_ever")]:
        if col in df.columns:
            s = df[col].astype(str).str.strip()
            df[out] = (s == "Ever").astype(float)
            df[out] = df[out].fillna(0.0)

    for col, out in [("snap_tot_hh_presurvey12m", "snap_tot_hh"),
                     ("tanf_tot_hh_presurvey12m", "tanf_tot_hh")]:
        if col in df.columns:
            df[out] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # === ED visit history (ed) ===
    # Administrative data: NaN means no ED record → fill with 0
    # Binary ED variables: "Yes"/"No" or already numeric 0/1
    _ed_binary = [
        "any_visit_pre_ed", "any_hosp_pre_ed", "any_out_pre_ed",
        "any_on_pre_ed", "any_off_pre_ed",
        "any_acsc_pre_ed", "any_chron_pre_ed", "any_inj_pre_ed",
        "any_skin_pre_ed", "any_abdo_pre_ed", "any_back_pre_ed",
        "any_heart_pre_ed", "any_head_pre_ed", "any_depres_pre_ed",
        "any_psysub_pre_ed",
        "any_hiun_pre_ed", "any_loun_pre_ed",
    ]
    for col in _ed_binary:
        if col not in df.columns:
            continue
        # Convert categorical to string first, then encode
        s = df[col].astype(str).str.strip()
        df[col] = (s == "Yes").astype(float)
        # Fill NaN (no ED record) with 0 (no visit)
        df[col] = df[col].fillna(0.0)

    # Numeric ED counts: NaN → 0 (no visits)
    _ed_counts = [
        "num_edcnnp_pre_ed", "num_edcnpa_pre_ed", "num_epct_pre_ed",
        "num_ne_pre_ed", "num_unclas_pre_ed",
    ]
    for col in _ed_counts:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # ED charges: NaN → 0 (no charges)
    for col in ["charg_tot_pre_ed", "ed_charg_tot_pre_ed"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # === Baseline survey (survey0m) ===

    # --- Binary need/access variables ---
    _s0m_binary = [
        "need_med_0m", "need_rx_0m", "rx_any_0m", "need_dent_0m",
        "doc_any_0m", "er_any_0m", "er_noner_0m",
        "hosp_any_0m",
    ]
    for col in _s0m_binary:
        if col not in df.columns:
            continue
        s = df[col].astype(str).str.strip()
        df[col] = (s == "Yes").astype(float)
        orig_na = df[col].isna() | (s == "nan") | (s == "")
        df.loc[orig_na, col] = np.nan

    # --- Numeric counts ---
    for col in ["rx_num_mod_0m", "doc_num_mod_0m", "er_num_mod_0m",
                "hosp_num_mod_0m", "total_hosp_0m"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # employ_hrs_0m (ordinal: work hours category)
    if "employ_hrs_0m" in df.columns:
        s = df["employ_hrs_0m"].astype(str).str.strip()
        _hrs_map = {
            "work <20 hrs/week": 0,
            "work 20-29 hrs/week": 1,
            "work 30+ hrs/week": 2,
            "don't currently work": np.nan,
        }
        df["employ_hrs_0m"] = s.map(_hrs_map).astype(float)
        df.loc[s == "nan", "employ_hrs_0m"] = np.nan

    # --- Reason for ER (binary) ---
    _er_reason = [
        "reason_er_need_0m", "reason_er_closed_0m", "reason_er_apt_0m",
        "reason_er_doc_0m", "reason_er_copay_0m", "reason_er_go_0m",
        "reason_er_other_0m", "reason_er_rx_0m", "reason_er_dont_0m",
    ]
    for col in _er_reason:
        if col not in df.columns:
            continue
        s = df[col].astype(str).str.strip()
        df[col] = (s == "Yes").astype(float)
        orig_na = df[col].isna() | (s == "nan") | (s == "")
        df.loc[orig_na, col] = np.nan

    # --- Diagnosis variables (binary) ---
    for dx in ["dia_dx_0m", "ast_dx_0m", "hbp_dx_0m", "emp_dx_0m",
               "chf_dx_0m", "dep_dx_0m"]:
        if dx not in df.columns:
            continue
        s = df[dx].astype(str).str.strip()
        df[dx] = (s == "Yes").astype(float)
        orig_na = df[dx].isna() | (s == "nan") | (s == "")
        df.loc[orig_na, dx] = np.nan

    # --- Demographics from survey0m ---
    # female_0m
    if "female_0m" in df.columns:
        s = df["female_0m"].astype(str).str.strip()
        df["female_0m"] = (s == "Female").astype(float)
        orig_na = df["female_0m"].isna() | (s == "nan") | (s == "")
        df.loc[orig_na, "female_0m"] = np.nan

    # employ_0m
    if "employ_0m" in df.columns:
        s = df["employ_0m"].astype(str).str.strip()
        df["employ_0m"] = (s == "Yes").astype(float)
        orig_na = df["employ_0m"].isna() | (s == "nan") | (s == "")
        df.loc[orig_na, "employ_0m"] = np.nan

    # employ_det_0m
    if "employ_det_0m" in df.columns:
        s = df["employ_det_0m"].astype(str).str.strip()
        df["employ_det_0m"] = (s == "Yes").astype(float)
        orig_na = df["employ_det_0m"].isna() | (s == "nan") | (s == "")
        df.loc[orig_na, "employ_det_0m"] = np.nan

    # hhinc_cat_0m (ordinal: dollar ranges → integers)
    if "hhinc_cat_0m" in df.columns:
        s = df["hhinc_cat_0m"].astype(str).str.strip()
        # Map dollar-range categories to ordinal integers
        # Sorted by upper bound; $0 = 0
        _inc_map = {
            "$0": 0, "$1-$2500": 1, "$2501-$5000": 2,
            "$5001-$7500": 3, "$7501-$10000": 4,
            "$10001-$12500": 5, "$12501-$15000": 6,
            "$15001-$17500": 7, "$17501-$20000": 8,
        }
        # Check if there are additional categories beyond the map
        for val in s.unique():
            if val not in _inc_map and val != "nan" and val != "":
                # Assign next available ordinal
                _inc_map[val] = max(_inc_map.values()) + 1
        df["hhinc_cat_0m"] = s.map(_inc_map).astype(float)
        df.loc[s == "nan", "hhinc_cat_0m"] = np.nan

    # edu_0m (ordinal: education level)
    if "edu_0m" in df.columns:
        s = df["edu_0m"].astype(str).str.strip()
        edu_map = {
            "less than hs": 0,
            "hs diploma or GED": 1,
            "vocational or 2-year degree": 2,
            "4-year degree": 3,
        }
        df["edu_0m"] = s.map(edu_map).astype(float)
        df.loc[s == "nan", "edu_0m"] = np.nan

    # living_arrange_0m (categorical → ordinal)
    if "living_arrange_0m" in df.columns:
        s = df["living_arrange_0m"].astype(str).str.strip()
        _living_map = {
            "Live alone": 0,
            "Live with partner/spouse": 1,
            "Live with other relatives": 2,
            "Live with parents": 3,
            "Live with friends": 4,
            "Other": 5,
        }
        df["living_arrange_0m"] = s.map(_living_map).astype(float)
        df.loc[s == "nan", "living_arrange_0m"] = np.nan

    # hhsize_0m (numeric)
    if "hhsize_0m" in df.columns:
        df["hhsize_0m"] = pd.to_numeric(df["hhsize_0m"], errors="coerce")

    # hhinc_pctfpl (numeric — use 0m, fallback to 12m)
    df["hhinc_pctfpl"] = pd.to_numeric(
        df["hhinc_pctfpl_0m"], errors="coerce"
    )
    if "hhinc_pctfpl_12m" in df.columns:
        df["hhinc_pctfpl"] = df["hhinc_pctfpl"].fillna(
            pd.to_numeric(df["hhinc_pctfpl_12m"], errors="coerce")
        )

    # num19_0m (numeric)
    if "num19_0m" in df.columns:
        df["num19_0m"] = pd.to_numeric(df["num19_0m"], errors="coerce")

    # === Inperson fallbacks for demographics ===
    # age (use inperson, fallback to birthyear)
    if "age_inp" in df.columns:
        df["age"] = pd.to_numeric(df["age_inp"], errors="coerce")
    else:
        df["age"] = 2008 - pd.to_numeric(df["birthyear"], errors="coerce")

    # race/ethnicity (from inperson)
    if "race_white_inp" in df.columns:
        df["race_white"] = (df["race_white_inp"] == "Yes").astype(float)
    if "race_black_inp" in df.columns:
        df["race_black"] = (df["race_black_inp"] == "Yes").astype(float)
    if "hispanic_inp" in df.columns:
        df["hispanic"] = (df["hispanic_inp"] == "No").astype(float)  # 1 = non-hispanic
    if "race_nwother_inp" in df.columns:
        df["race_other"] = (
            1 - df["race_white"].fillna(0) - df["race_black"].fillna(0)
        )

    # Pre-existing conditions (from inperson, only those not in survey0m)
    for dx, col in [("ast", "ast_dx_pre_lottery_inp"),
                    ("dia", "dia_dx_pre_lottery_inp"),
                    ("hbp", "hbp_dx_pre_lottery_inp"),
                    ("chl", "chl_dx_pre_lottery_inp")]:
        if col in df.columns and f"dx_{dx}" not in df.columns:
            df[f"dx_{dx}"] = (df[col] == "Yes").astype(float)

    # ED pre-visit (from ed)
    if "any_visit_pre_ed" in df.columns:
        df["ed_pre_visit"] = df["any_visit_pre_ed"].astype(float)

    # === Paper 3 covariates (minimal) ===
    df["X3_income"] = df["hhinc_pctfpl"]
    if "num19_0m" in df.columns:
        df["X3_children"] = df["num19_0m"].fillna(0).clip(lower=0)
    else:
        df["X3_children"] = (df["numhh"] - 1).clip(lower=0)

    # === Propensity score confounders ===
    df["X_conf_numhh"] = df["numhh"]
    df["X_conf_week"] = df["week_list"].str.extract(r"Week (\d+)").astype(float)

    return df


def filter_on_feature_completeness(df, feature_cols):
    """Return a boolean mask: True only where ALL listed features are non-NaN."""
    mask = pd.Series(True, index=df.index)
    for col in feature_cols:
        if col in df.columns:
            mask &= df[col].notna()
    return mask


def filter_samples(df):
    """Create sample indicators for different papers.

    The paper filters on: survey response + cost non-missing + outcome non-missing.
    ED/SNAP/TANF variables are administrative (filled 0 when absent).
    Survey covariate NaN stays NaN and is handled by imputation or sample exclusion.
    """
    # Base: baseline + 12m survey responders (Paper 1, ~23K)
    # Use returned_12m (matches paper's 23,777) instead of sample_12m_resp
    # (23,741). The difference is 36 zero-weight respondents who returned
    # the survey but are excluded from sample_12m_resp.
    df["sample_paper1"] = (
        (df["sample_0m"] == "In 0m mail survey sample") &
        (df["returned_12m"] == "Yes")
    )

    # Paper 1: cost non-missing AND outcome non-missing
    # Use health_gen_bin_12m (before NaN→0 conversion) for the outcome filter,
    # matching the paper's sample sizes exactly (rx=18,062, doc=23,119).
    df["sample_paper1_rx"] = (
        df["sample_paper1"]
        & df["rx_num_mod_12m"].notna()
        & df["health_gen_bin_12m"].notna()
    )
    df["sample_paper1_doc"] = (
        df["sample_paper1"]
        & df["doc_num_mod_12m"].notna()
        & df["health_gen_bin_12m"].notna()
    )

    # Inperson responders
    df["sample_inperson"] = (df["sample_resp_inp"] == "Respondent")

    # Paper 3 wide sample: baseline + 12m responders with baseline income and enrollment.
    df["sample_paper3"] = (
        df["sample_paper1"]
        & df["hhinc_pctfpl"].notna()
        & df["M_enrolled"].notna()
    )

    # Paper 3 strict sample: align to Sun (2026) OHIE sample used in Table 1.
    # Requires respondents to both initial and main surveys, baseline targeting
    # variables (income and number of children), and complete 12m health/utilization
    # measures used to construct benefit and cost estimates.
    df["sample_paper3_strict"] = (
        (df["sample_0m"] == "In 0m mail survey sample")
        & (df["returned_12m"] == "Yes")
        & df["hhinc_pctfpl_0m"].notna()
        & df["num19_0m"].notna()
        & df["health_gen_bin_12m"].notna()
        & df["rx_num_mod_12m"].notna()
        & df["doc_num_mod_12m"].notna()
        & df["er_num_mod_12m"].notna()
        & df["hosp_num_mod_12m"].notna()
        & df["M_enrolled"].notna()
    )

    for name, col in [("Paper 1 (rx)", "sample_paper1_rx"),
                       ("Paper 1 (doc)", "sample_paper1_doc"),
                       ("Paper 1 (any)", "sample_paper1"),
                       ("Inperson", "sample_inperson"),
                       ("Paper 3", "sample_paper3"),
                       ("Paper 3 strict", "sample_paper3_strict")]:
        print(f"  {name}: {df[col].sum()}")

    return df


def finalize_columns(df):
    """Select and order final columns for output."""
    # Core columns
    id_cols = ["person_id", "household_id"]
    treatment_col = ["treatment"]

    # Outcome
    y_cols = ["Y_health_12m", "Y_health_0m", "Y_depression_inp"]

    # Cost variables
    c_cols = ["C_rx_12m", "C_doc_12m", "C_rx_inp", "C_doc_inp",
              "C_annual_count", "C_annual_spend"]
    if "C_ed_charges" in df.columns:
        c_cols.append("C_ed_charges")

    # Enrollment and utilization intermediates
    m_cols = ["M_enrolled", "H_rx_count", "H_doc_count", "H_er_count",
              "H_hosp_count", "H_total_count", "H_doc_count_annual",
              "H_er_count_annual", "H_hosp_count_annual", "H_spend_12m"]

    # Paper 1 covariates — full Table 3 set for IF
    x1_cols = list(IF_FEATURES)

    # Supplemental covariates not in Table 3 but used internally
    x_extra = ["age", "race_white", "race_black", "hispanic", "race_other",
               "dx_ast", "dx_dia", "dx_hbp", "dx_chl", "dx_dep",
               "ed_pre_visit", "income_pctfpl"]

    # Paper 3 covariates (minimal)
    x3_cols = ["X3_income", "X3_children"]

    # Propensity confounders
    prop_cols = ["X_conf_numhh", "X_conf_week"]

    # Weights
    weight_cols = ["weight_12m", "weight_total_inp"]

    # Sample indicators
    sample_cols = ["sample_paper1", "sample_paper1_rx", "sample_paper1_doc",
                   "sample_inperson", "sample_paper3", "sample_paper3_strict"]

    all_cols = (id_cols + treatment_col + y_cols + c_cols + m_cols +
                x1_cols + x_extra + x3_cols + prop_cols + weight_cols + sample_cols)

    # Only keep columns that exist
    all_cols = [c for c in all_cols if c in df.columns]
    # Deduplicate while preserving order
    seen = set()
    unique_cols = []
    for c in all_cols:
        if c not in seen:
            seen.add(c)
            unique_cols.append(c)
    return df[unique_cols]


def split_train_test(df):
    """Split into train/test (50/50) stratified by numhh x treatment, per Paper 1."""
    rng = np.random.RandomState(SEED)
    df = df.copy()
    df["_rand"] = rng.uniform(size=len(df))
    df = df.sort_values("_rand").drop(columns="_rand")

    # Stratify by numhh and treatment
    train_idx_list = []
    test_idx_list = []
    for _, group in df.groupby(["numhh", "treatment"]):
        n = len(group)
        mid = n // 2
        train_idx_list.append(group.index[:mid])
        test_idx_list.append(group.index[mid:])

    train_idx = train_idx_list[0].append(train_idx_list[1:])
    test_idx = test_idx_list[0].append(test_idx_list[1:])
    df["split"] = "test"
    df.loc[train_idx, "split"] = "train"

    return df


def validate(df):
    """Basic validation checks."""
    print("\n=== Validation ===")
    for sample_name, mask_col in [("Paper 1 (rx)", "sample_paper1_rx"),
                                   ("Paper 1 (doc)", "sample_paper1_doc"),
                                   ("Paper 3", "sample_paper3"),
                                   ("Paper 3 strict", "sample_paper3_strict")]:
        mask = df[mask_col]
        if mask.sum() == 0:
            continue
        sub = df[mask]
        W = sub["treatment"]
        Y = sub["Y_health_12m"]
        ate = Y[W == 1].mean() - Y[W == 0].mean()  # simple difference in means (unweighted)
        print(f"  {sample_name}: n={len(sub)}, "
              f"P(W=1)={W.mean():.3f}, "
              f"P(Y=1|W=1)={Y[W==1].mean():.3f}, "
              f"P(Y=1|W=0)={Y[W==0].mean():.3f}, "
              f"ATE={ate:.4f}")

        # Cost means
        for c_col in ["C_rx_12m", "C_doc_12m"]:
            if c_col in sub.columns:
                print(f"    E[{c_col}|W=1]={sub.loc[W==1, c_col].mean():.3f}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Load and merge
    df = load_and_merge()

    # Step 2: Encode treatment
    df = encode_treatment(df)

    # Step 3: Encode outcomes
    df = encode_outcomes(df)

    # Step 4: Encode costs
    df = encode_costs(df)

    # Step 5: Encode covariates (ALL Table 3 variables, NaN preserved)
    print("\nEncoding covariates...")
    df = encode_covariates(df)

    # Step 6: Filter samples (with feature completeness)
    print("\n=== Sample sizes ===")
    df = filter_samples(df)

    # Step 7: Finalize columns
    df = finalize_columns(df)

    # Step 8: Train/test split (Paper 1 style)
    df = split_train_test(df)

    # Step 9: Validate
    validate(df)

    # Step 10: Save
    df.to_csv(OUT_DIR / "ohie_processed.csv", index=False)
    print(f"\nSaved {len(df)} rows to {OUT_DIR / 'ohie_processed.csv'}")

    df[df["split"] == "train"].to_csv(OUT_DIR / "ohie_train.csv", index=False)
    df[df["split"] == "test"].to_csv(OUT_DIR / "ohie_test.csv", index=False)
    print(f"  train: {(df['split']=='train').sum()}, test: {(df['split']=='test').sum()}")

    # Metadata
    metadata = {
        "description": "OHIE dataset preprocessed for CATE experiments (Paper 1 Table 3 alignment)",
        "total_rows": len(df),
        "feature_sets": {
            "IF_FEATURES": IF_FEATURES,
            "LINEAR_FEATURES": LINEAR_FEATURES,
            "PAPER3_FEATURES": PAPER3_FEATURES,
        },
        "papers": {
            "paper1": {
                "name": "Treatment Allocation under Uncertain Costs",
                "Y": "Y_health_12m (binary self-reported health)",
                "C_options": ["C_rx_12m (prescription drugs)", "C_doc_12m (outpatient visits)"],
                "sample_col": "sample_paper1_rx or sample_paper1_doc",
                "train_test_split": "50/50 stratified by numhh x treatment",
            },
            "paper3": {
                "name": "EWM with Constraints",
                "Y": "Y_health_12m (binary self-reported health)",
                "C": "C_annual_spend = M_enrolled * H_spend_12m",
                "X": "X3_income, X3_children",
                "sample_col": "sample_paper3 or sample_paper3_strict",
                "policy_class": "income threshold varying by number of children",
            },
        },
        "columns": list(df.columns),
    }

    with open(OUT_DIR / "ohie_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print("Saved metadata.")


if __name__ == "__main__":
    main()

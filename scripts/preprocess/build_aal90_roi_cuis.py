#!/usr/bin/env python3
"""
Builds and verifies `configs/aal90_roi_cuis.csv` for the 90 cerebral ROIs
of the canonical AAL-90 atlas (Tzourio-Mazoyer et al., 2002; labels 1..90 of
AAL1_1mm_197x233x189.nii.gz), matching KGT (Zhao, Ding, & Liu, MedIA 2026).

Every ROI's UMLS CUI is resolved and verified directly against the local UMLS
Metathesaurus (`MRCONSO.RRF` + `MRSTY.RRF`) via DuckDB, preferring anatomical
semantic types (bpoc, blor, tisu, anst) and authoritative vocabularies (FMA,
SNOMEDCT_US, MSH, NCI).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd


# Canonical 45 bilateral cerebral ROI pairs (labels 1..90 of AAL1 / AAL-90).
# Each entry: (base_aal_name, anatomical_name, [search_terms ordered by preference])
AAL90_PAIRS: list[tuple[str, str, list[str]]] = [
    ("Precentral", "Precentral gyrus", ["Precentral gyrus", "Precentral Gyrus", "Primary motor cortex"]),
    ("Frontal_Sup", "Superior frontal gyrus", ["Superior frontal gyrus", "Dorsolateral superior frontal gyrus"]),
    ("Frontal_Sup_Orb", "Orbital part of superior frontal gyrus", ["Orbital part of superior frontal gyrus", "Orbital gyri", "Superior frontal gyrus"]),
    ("Frontal_Mid", "Middle frontal gyrus", ["Middle frontal gyrus"]),
    ("Frontal_Mid_Orb", "Orbital part of middle frontal gyrus", ["Orbital part of middle frontal gyrus", "Orbital gyri", "Middle frontal gyrus"]),
    ("Frontal_Inf_Oper", "Opercular part of inferior frontal gyrus", ["Opercular part of inferior frontal gyrus", "Pars opercularis", "Inferior frontal gyrus"]),
    ("Frontal_Inf_Tri", "Triangular part of inferior frontal gyrus", ["Triangular part of inferior frontal gyrus", "Pars triangularis", "Inferior frontal gyrus"]),
    ("Frontal_Inf_Orb", "Orbital part of inferior frontal gyrus", ["Orbital part of inferior frontal gyrus", "Pars orbitalis", "Inferior frontal gyrus"]),
    ("Rolandic_Oper", "Rolandic operculum", ["Frontoparietal operculum", "Central operculum", "Rolandic operculum", "Parietal operculum"]),
    ("Supp_Motor_Area", "Supplementary motor area", ["Supplementary motor area", "Supplementary motor cortex"]),
    ("Olfactory", "Olfactory cortex", ["Olfactory cortex", "Primary olfactory cortex", "Olfactory bulb"]),
    ("Frontal_Sup_Medial", "Medial superior frontal gyrus", ["Medial frontal gyrus", "Medial superior frontal gyrus", "Superior frontal gyrus"]),
    ("Frontal_Mid_Orb_Med", "Medial orbital gyrus", ["Medial orbital gyrus", "Orbital gyri", "Orbitofrontal cortex"]),
    ("Rectus", "Gyrus rectus", ["Gyrus rectus", "Straight gyrus"]),
    ("Insula", "Insula", ["Insular cortex", "Insula", "Cerebral insula"]),
    ("Cingulum_Ant", "Anterior cingulate gyrus", ["Anterior cingulate cortex", "Anterior cingulate gyrus", "Cingulate gyrus"]),
    ("Cingulum_Mid", "Middle cingulate gyrus", ["Middle cingulate gyrus", "Middle cingulate cortex", "Cingulate gyrus"]),
    ("Cingulum_Post", "Posterior cingulate gyrus", ["Posterior cingulate cortex", "Posterior cingulate gyrus", "Cingulate gyrus"]),
    ("Hippocampus", "Hippocampus", ["Hippocampus", "Hippocampus proper"]),
    ("ParaHippocampal", "Parahippocampal gyrus", ["Parahippocampal gyrus"]),
    ("Amygdala", "Amygdala", ["Amygdala", "Amygdaloid body"]),
    ("Calcarine", "Calcarine cortex", ["Calcarine sulcus", "Calcarine cortex", "Primary visual cortex"]),
    ("Cuneus", "Cuneus", ["Cuneus", "Cuneus of occipital lobe"]),
    ("Lingual", "Lingual gyrus", ["Lingual gyrus"]),
    ("Occipital_Sup", "Superior occipital gyrus", ["Superior occipital gyrus"]),
    ("Occipital_Mid", "Middle occipital gyrus", ["Middle occipital gyrus"]),
    ("Occipital_Inf", "Inferior occipital gyrus", ["Inferior occipital gyrus"]),
    ("Fusiform", "Fusiform gyrus", ["Fusiform gyrus", "Occipitotemporal gyrus"]),
    ("Postcentral", "Postcentral gyrus", ["Postcentral gyrus", "Primary somatosensory cortex"]),
    ("Parietal_Sup", "Superior parietal lobule", ["Superior parietal lobule", "Superior parietal gyrus"]),
    ("Parietal_Inf", "Inferior parietal lobule", ["Inferior parietal lobule", "Inferior parietal gyrus"]),
    ("SupraMarginal", "Supramarginal gyrus", ["Supramarginal gyrus"]),
    ("Angular", "Angular gyrus", ["Angular gyrus"]),
    ("Precuneus", "Precuneus", ["Precuneus"]),
    ("Paracentral_Lobule", "Paracentral lobule", ["Paracentral lobule"]),
    ("Caudate", "Caudate nucleus", ["Caudate nucleus"]),
    ("Putamen", "Putamen", ["Putamen"]),
    ("Pallidum", "Globus pallidus", ["Globus pallidus", "Lentiform nucleus", "Pallidum"]),
    ("Thalamus", "Thalamus", ["Thalamus"]),
    ("Heschl", "Heschl gyrus", ["Transverse temporal gyrus", "Heschl's gyrus", "Primary auditory cortex"]),
    ("Temporal_Sup", "Superior temporal gyrus", ["Superior temporal gyrus"]),
    ("Temporal_Pole_Sup", "Superior temporal pole", ["Temporal pole", "Superior temporal gyrus"]),
    ("Temporal_Mid", "Middle temporal gyrus", ["Middle temporal gyrus"]),
    ("Temporal_Pole_Mid", "Middle temporal pole", ["Temporal pole", "Middle temporal gyrus"]),
    ("Temporal_Inf", "Inferior temporal gyrus", ["Inferior temporal gyrus"]),
]

# Standard AAL1 exact region names for pair index 12 (Frontal_Med_Orb)
AAL90_EXACT_BASES = [p[0] for p in AAL90_PAIRS]
AAL90_EXACT_BASES[12] = "Frontal_Med_Orb"

ANAT_TUIS = ("T023", "T029", "T024", "T017", "T030")  # bpoc, blor, tisu, anst, bsp
SAB_PRIORITY = {
    "MSH": 0,
    "SNOMEDCT_US": 1,
    "FMA": 2,
    "NCI": 3,
    "MTH": 4,
    "UWDA": 5,
    "NEU": 6,
}


def build_aal90_cuis(mrconso_path: Path, mrsty_path: Path, out_csv: Path) -> pd.DataFrame:
    assert len(AAL90_PAIRS) == 45
    all_terms = sorted({t.lower() for _, _, terms in AAL90_PAIRS for t in terms})

    con = duckdb.connect()
    mrconso_sql = str(mrconso_path.resolve()).replace("\\", "/")
    mrsty_sql = str(mrsty_path.resolve()).replace("\\", "/")
    terms_sql = ",".join("'" + t.replace("'", "''") + "'" for t in all_terms)

    mrconso_cols = (
        "['CUI','LAT','TS','LUI','STT','SUI','ISPREF','AUI','SAUI','SCUI',"
        "'SDUI','SAB','TTY','CODE','STR','SRL','SUPPRESS','CVF','_END']"
    )
    mrsty_cols = "['CUI','TUI','STN','STY','ATUI','CVF','_END']"

    print("[aal90] Querying UMLS MRCONSO.RRF + MRSTY.RRF for exact anatomical CUIs...", flush=True)
    matches = con.execute(
        f"""
        WITH sty AS (
            SELECT CUI AS cui, TUI AS tui, STY AS sty_name
            FROM read_csv(
                '{mrsty_sql}',
                delim='|', header=FALSE, quote='', escape='', ignore_errors=TRUE,
                names={mrsty_cols}
            )
        ),
        conso AS (
            SELECT
                CUI  AS cui,
                LAT  AS lat,
                TS   AS ts,
                STT  AS stt,
                ISPREF AS ispref,
                SAB  AS sab,
                STR  AS str_val,
                LOWER(TRIM(STR)) AS str_lower
            FROM read_csv(
                '{mrconso_sql}',
                delim='|', header=FALSE, quote='', escape='', ignore_errors=TRUE,
                names={mrconso_cols}
            )
            WHERE LAT = 'ENG'
              AND LOWER(TRIM(STR)) IN ({terms_sql})
        )
        SELECT DISTINCT
            c.cui, c.str_lower, c.str_val, c.sab, c.ts, c.ispref,
            s.tui, s.sty_name
        FROM conso c
        LEFT JOIN sty s ON c.cui = s.cui
        """
    ).df()

    # Also grab preferred English name (TS='P', ISPREF='Y') for all matched CUIs
    matched_cuis = sorted(matches["cui"].dropna().unique().tolist())
    cuis_sql = ",".join(f"'{c}'" for c in matched_cuis)
    pref_df = con.execute(
        f"""
        SELECT CUI AS cui, STR AS pref_name, SAB AS sab, TS AS ts, ISPREF AS ispref
        FROM read_csv(
            '{mrconso_sql}',
            delim='|', header=FALSE, quote='', escape='', ignore_errors=TRUE,
            names={mrconso_cols}
        )
        WHERE LAT = 'ENG'
          AND TS = 'P'
          AND ISPREF = 'Y'
          AND CUI IN ({cuis_sql})
        """
    ).df()
    con.close()

    pref_df["sab_rank"] = pref_df["sab"].map(lambda s: SAB_PRIORITY.get(s, 99))
    pref_map = (
        pref_df.sort_values("sab_rank")
        .drop_duplicates("cui")
        .set_index("cui")["pref_name"]
        .to_dict()
    )

    def pick_best_cui(search_terms: list[str]) -> tuple[str, str, str, str]:
        all_anat_cuis: set[str] = set()
        best: tuple[str, str, str] | None = None
        for term in search_terms:
            sub = matches[matches["str_lower"] == term.lower()].copy()
            if sub.empty:
                continue
            sub["pref_str"] = sub["cui"].map(lambda c: str(pref_map.get(c, "")).lower())
            # Filter out non-human species-specific concepts (e.g. Macaque only, Rat only)
            non_human = sub["pref_str"].str.contains("macaque|mouse|rat|rodent|monkey", regex=True)
            if (~non_human).any():
                sub = sub[~non_human]
            sub["is_anat"] = sub["tui"].isin(ANAT_TUIS).astype(int)
            sub["is_bpoc"] = (sub["tui"] == "T023").astype(int)
            # Lower numeric CUI id => older core UMLS concept heavily indexed in SemMedDB (e.g. C0019564 Hippocampus)
            sub["cui_num"] = sub["cui"].str.slice(1).astype(int)
            sub["sab_rank"] = sub["sab"].map(lambda s: SAB_PRIORITY.get(s, 99))
            sub["is_p"] = (sub["ts"] == "P").astype(int)

            anat_only = sub[sub["is_anat"] == 1]
            all_anat_cuis.update(anat_only["cui"].unique().tolist())

            if best is None:
                sub = sub.sort_values(
                    by=["is_anat", "is_bpoc", "cui_num", "sab_rank", "is_p"],
                    ascending=[False, False, True, True, False],
                )
                top = sub.iloc[0]
                cui = str(top["cui"])
                pref = str(pref_map.get(cui, top["str_val"]))
                sty = str(top["sty_name"])
                best = (cui, pref, sty)
        if best is None:
            raise RuntimeError(f"No UMLS CUI match found for terms: {search_terms}")
        aliases = ";".join(sorted(all_anat_cuis | {best[0]}))
        return best[0], best[1], best[2], aliases

    rows = []
    roi_id = 1
    for idx, ((_, anat_name, search_terms), aal_base) in enumerate(zip(AAL90_PAIRS, AAL90_EXACT_BASES)):
        cui, pref_name, sty_name, alias_cuis = pick_best_cui(search_terms)
        for hemi, hemi_word in [("L", "Left"), ("R", "Right")]:
            rows.append(
                {
                    "roi_id": roi_id,
                    "aal_name": f"{aal_base}_{hemi}",
                    "anatomical_name": anat_name,
                    "full_name": f"{hemi_word} {anat_name.lower()}",
                    "hemisphere": hemi,
                    "cui": cui,
                    "alias_cuis": alias_cuis,
                    "umls_preferred_name": pref_name,
                    "umls_semtype": sty_name,
                }
            )
            roi_id += 1

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[aal90] Saved {len(df)} AAL-90 ROIs ({df['cui'].nunique()} unique anatomical CUIs) -> {out_csv}", flush=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified AAL-90 ROI-to-UMLS-CUI CSV")
    parser.add_argument("--mrconso", default="data/raw/kg/umls/MRCONSO.RRF")
    parser.add_argument("--mrsty", default="data/raw/kg/umls/MRSTY.RRF")
    parser.add_argument("--out", default="configs/aal90_roi_cuis.csv")
    args = parser.parse_args()
    df = build_aal90_cuis(Path(args.mrconso), Path(args.mrsty), Path(args.out))
    print(df[["roi_id", "aal_name", "anatomical_name", "cui", "umls_preferred_name", "umls_semtype"]].drop_duplicates("anatomical_name").to_string(index=False))


if __name__ == "__main__":
    main()

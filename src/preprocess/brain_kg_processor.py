"""
KGT Brain Medical Knowledge Graph Extraction Processor (Section 3.2.1 & Table 1)

Implements the 4-stage automated KG construction pipeline from:
  Zhao, Ding, & Liu (2026), "KGT: Knowledge-guided graph transformer for
  neurodegenerative disease diagnosis and brain age prediction with MRI",
  Medical Image Analysis 113, 104143.

Outputs `<out_dir>/<out_file>` (default `brain_kg.parquet`) formatted directly
for contrastive SBERT fine-tuning (Section 3.2.2).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from src.utils import ParameterKeys


# ============================================================
# 0. Seed Concepts & Domain Constraints (KGT Section 3.2.1)
# ============================================================
DISEASE_SEED_CUIS: set[str] = {
    "C0002395",  # Alzheimer's Disease
    "C1270972",  # Mild Cognitive Impairment
    "C0497327",  # Dementia
    "C0524851",  # Neurodegenerative Disorders
    "C0235946",  # Cerebral Atrophy
    "C0002716",  # Amyloid beta-Protein
    "C0085199",  # tau Proteins
    "C0030567",  # Parkinson Disease (matches KGT multi-disease KG)
}

# Allowed UMLS semantic types (ROIs, symptoms/phenotypes, diseases, drugs, genes, therapies)
ALLOWED_SEMTYPES: set[str] = {
    "bpoc", "blor", "tisu", "anst", "bsoj",  # Brain ROIs / anatomy
    "dsyn", "mobd", "patf",                  # Diseases / pathology
    "sosy", "fndg", "menp",                  # Symptoms / phenotypic abnormalities / cognitive functions
    "gngm", "aapp", "bacs",                  # Genes / proteins / biomarkers
    "phsu", "orch", "topp", "diap",          # Drugs / therapeutic & diagnostic procedures
}

# UMLS TUI -> SemMedDB 4-letter semantic type abbreviation (for MRSTY.RRF filtering)
TUI_TO_SEMTYPE: dict[str, str] = {
    "T023": "bpoc",
    "T029": "blor",
    "T024": "tisu",
    "T017": "anst",
    "T030": "bsoj",
    "T047": "dsyn",
    "T048": "mobd",
    "T046": "patf",
    "T184": "sosy",
    "T033": "fndg",
    "T041": "menp",
    "T028": "gngm",
    "T116": "aapp",
    "T123": "bacs",
    "T121": "phsu",
    "T109": "orch",
    "T061": "topp",
    "T060": "diap",
}

# ADERC BRAT entity types -> UMLS semantic type abbreviations
ADERC_SEMTYPE_MAP: dict[str, str | None] = {
    "disease": "dsyn",
    "gene": "gngm",
    "drug": "phsu",
    "method": "diap",
    "mutation": "gngm",
    "pathway": "patf",
    "other": None,
    "species": "euka",  # intentionally excluded by ALLOWED_SEMTYPES
}

# Canonical relation mapping (Stage 3: Relation Disambiguation)
RELATION_CANONICAL_MAP: dict[str, str] = {
    # SemMedDB
    "causes": "causes",
    "cause": "causes",
    "induces": "causes",
    "diagnoses": "diagnoses",
    "help_diagnose": "diagnoses",
    "coexists_with": "coexists_with",
    "location_of": "location_of",
    "located_in": "location_of",
    "associated_with": "associated_with",
    "related_to": "associated_with",
    "interacts_with": "interacts_with",
    "part_of": "part_of",
    "affects": "affects",
    "treats": "treats",
    "prevents": "prevents",
    "predisposes": "predisposes",
    "disrupts": "disrupts",
    "augments": "augments",
    "inhibits": "inhibits",
    "stimulates": "stimulates",
    "isa": "is_a",
    # ADERC
    "treatment_for": "treats",
    "risk_factor_of": "predisposes",
    "hyponym_of": "is_a",
    "characteristic_of": "associated_with",
    "treatment_target_for": "associated_with",
    # BioRel
    "may_treat": "treats",
    "may_prevent": "prevents",
    "anatomic_structure_is_physical_part_of": "part_of",
    "has_physical_part_of_anatomic_structure": "has_part",
    "disease_has_associated_anatomic_site": "location_of",
    "disease_has_primary_anatomic_site": "location_of",
    "is_associated_anatomic_site_of": "location_of",
    "is_primary_anatomic_site_of_disease": "location_of",
    "is_location_of_biological_process": "location_of",
    "biological_process_has_associated_location": "location_of",
    "gene_product_has_associated_anatomy": "location_of",
    "gene_product_plays_role_in_biological_process": "affects",
    "biological_process_involves_gene_product": "associated_with",
    # Keep negated forms until Stage 4 so contradictions can be detected & removed
    "neg_treats": "neg_treats",
    "neg_causes": "neg_causes",
    "neg_associated_with": "neg_associated_with",
    "neg_affects": "neg_affects",
    "neg_interacts_with": "neg_interacts_with",
    "neg_coexists_with": "neg_coexists_with",
    "neg_diagnoses": "neg_diagnoses",
    "neg_prevents": "neg_prevents",
    "neg_disrupts": "neg_disrupts",
    "neg_predisposes": "neg_predisposes",
    "neg_augments": "neg_augments",
    "neg_inhibits": "neg_inhibits",
    "neg_stimulates": "neg_stimulates",
    "neg_location_of": "neg_location_of",
    "neg_part_of": "neg_part_of",
}

# Implausible (head_semtype, relation, tail_semtype) rules (Stage 1)
IMPLAUSIBLE_RULES: list[tuple[set[str], str, set[str]]] = [
    ({"dsyn", "mobd"}, "treats", {"dsyn", "mobd"}),   # disease --treats--> disease
    ({"bpoc", "blor"}, "treats", {"dsyn", "mobd"}),   # brain ROI --treats--> disease
    ({"dsyn", "mobd"}, "part_of", {"phsu", "orch"}),  # disease --part_of--> drug
]

DEFAULT_ADERC_COL_MAP: dict[str, str] = {
    "head_entity": "head_text",
    "tail_entity": "tail_text",
    "head_type": "head_semtype",
    "tail_type": "tail_semtype",
}

DEFAULT_BIOREL_COL_MAP: dict[str, str] = {
    "head_id": "head_cui",
    "tail_id": "tail_cui",
    "head": "head_text",
    "tail": "tail_text",
}

_AGCT_RE = re.compile(r'^\s*"([^"]+)"\s+(?:refers to|is|are|denotes|means)\s+(.+)$', re.IGNORECASE)


class BioBERTDisambiguatorBase:
    """Shared BioBERT mean-pooled L2-normalized embedding helper."""

    def __init__(self, device: str = "cuda", model_name: str = "dmis-lab/biobert-v1.1") -> None:
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = (
            AutoModel.from_pretrained(model_name, use_safetensors=True)
            .to(self.device)
            .eval()
        )

    @torch.no_grad()
    def embed_batch(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        outs = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            enc = self.tokenizer(
                chunk, padding=True, truncation=True, max_length=128, return_tensors="pt"
            ).to(self.device)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=(self.device.type == "cuda"),
            ):
                out = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out.float() * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            outs.append(F.normalize(pooled, p=2, dim=-1).cpu())
        return torch.cat(outs, dim=0)


class BioBERTCUIDisambiguator(BioBERTDisambiguatorBase):
    """
    QuickUMLS + BioBERT CUI disambiguator (used when a prebuilt QuickUMLS index dir is provided).
    """

    def __init__(
        self,
        quickumls_dir: str,
        umls_mrdef_dict: dict[str, str],
        device: str = "cuda",
        model_name: str = "dmis-lab/biobert-v1.1",
    ) -> None:
        from quickumls import QuickUMLS

        super().__init__(device=device, model_name=model_name)
        self.matcher = QuickUMLS(quickumls_dir, overlapping_criteria="score", threshold=0.7)
        self.mrdef = umls_mrdef_dict
        self._cache: dict[tuple[str, str], str | None] = {}

    def resolve(self, surface_form: str, context_def: str | None = None) -> str | None:
        key = (surface_form.lower(), context_def or "")
        if key in self._cache:
            return self._cache[key]

        matches = self.matcher.match(surface_form, best_match=False)
        cand_cuis = list({m["cui"] for group in matches for m in group})
        if not cand_cuis:
            self._cache[key] = None
            return None
        if len(cand_cuis) == 1:
            self._cache[key] = cand_cuis[0]
            return cand_cuis[0]

        query_text = context_def if context_def else surface_form
        cand_defs = [self.mrdef.get(c, surface_form) for c in cand_cuis]
        embs = self.embed_batch([query_text] + cand_defs)
        sims = (embs[0:1] @ embs[1:].T).squeeze(0)
        best_cui = cand_cuis[int(sims.argmax().item())]
        self._cache[key] = best_cui
        return best_cui

    def resolve_many(
        self, pairs: list[tuple[str, str | None]]
    ) -> list[str | None]:
        return [self.resolve(s, d) for s, d in pairs]


class DuckDBUMLSDisambiguator(BioBERTDisambiguatorBase):
    """
    Fast vectorized UMLS MRCONSO + MRSTY candidate retrieval via DuckDB, followed by
    batched GPU BioBERT cosine similarity matching against UMLS MRDEF definitions.
    """

    def __init__(
        self,
        mrconso_path: str,
        mrsty_path: str,
        umls_mrdef_dict: dict[str, str],
        allowed_semtypes: set[str],
        device: str = "cuda",
        model_name: str = "dmis-lab/biobert-v1.1",
    ) -> None:
        super().__init__(device=device, model_name=model_name)
        self.mrconso_path = str(Path(mrconso_path).resolve()).replace("\\", "/")
        self.mrsty_path = str(Path(mrsty_path).resolve()).replace("\\", "/")
        self.mrdef = umls_mrdef_dict
        self.allowed_tuis = sorted(
            tui for tui, st in TUI_TO_SEMTYPE.items() if st in allowed_semtypes
        )

    def resolve_many(self, pairs: list[tuple[str, str | None]]) -> list[str | None]:
        import duckdb

        if not pairs:
            return []

        unique_terms = sorted({s.strip().lower() for s, _ in pairs if s and s.strip()})
        if not unique_terms:
            return [None] * len(pairs)

        con = duckdb.connect()
        terms_df = pd.DataFrame({"term": unique_terms})
        con.register("query_terms", terms_df)

        mrconso_cols = (
            "['CUI','LAT','TS','LUI','STT','SUI','ISPREF','AUI','SAUI','SCUI',"
            "'SDUI','SAB','TTY','CODE','STR','SRL','SUPPRESS','CVF','_END']"
        )
        mrsty_cols = "['CUI','TUI','STN','STY','ATUI','CVF','_END']"
        tuis_sql = ",".join(f"'{t}'" for t in self.allowed_tuis)

        cand_df = con.execute(
            f"""
            WITH sty AS (
                SELECT DISTINCT CUI AS cui, TUI AS tui
                FROM read_csv(
                    '{self.mrsty_path}',
                    delim='|', header=FALSE, quote='', escape='', ignore_errors=TRUE,
                    names={mrsty_cols}
                )
                WHERE TUI IN ({tuis_sql})
            ),
            conso AS (
                SELECT DISTINCT CUI AS cui, LOWER(TRIM(STR)) AS term
                FROM read_csv(
                    '{self.mrconso_path}',
                    delim='|', header=FALSE, quote='', escape='', ignore_errors=TRUE,
                    names={mrconso_cols}
                )
                WHERE LAT = 'ENG'
                  AND LOWER(TRIM(STR)) IN (SELECT term FROM query_terms)
            )
            SELECT DISTINCT c.term, c.cui
            FROM conso c
            INNER JOIN sty s ON c.cui = s.cui
            """
        ).df()
        con.close()

        term_to_cuis: dict[str, list[str]] = (
            cand_df.groupby("term")["cui"].apply(lambda s: sorted(set(s))).to_dict()
        )

        # Partition into unambiguous (<=1 candidate) vs ambiguous (>1 candidates)
        results: list[str | None] = [None] * len(pairs)
        ambig_indices: list[int] = []
        ambig_queries: list[str] = []
        ambig_cand_lists: list[list[str]] = []
        all_needed_cuis: set[str] = set()

        for idx, (surf, ctx) in enumerate(pairs):
            term = (surf or "").strip().lower()
            cands = term_to_cuis.get(term, [])
            if len(cands) == 1:
                results[idx] = cands[0]
            elif len(cands) > 1:
                ambig_indices.append(idx)
                ambig_queries.append(ctx if ctx else surf)
                # Cap extreme polysemy at 12 candidates (prioritize core lower CUI IDs)
                top_cands = cands[:12]
                ambig_cand_lists.append(top_cands)
                all_needed_cuis.update(top_cands)

        if ambig_indices:
            print(
                f"[BrainKGProcessor] BioBERT disambiguating {len(ambig_indices):,} ambiguous "
                f"mentions across {len(all_needed_cuis):,} candidate CUIs...",
                flush=True,
            )
            cand_cui_list = sorted(all_needed_cuis)
            cui_to_idx = {c: i for i, c in enumerate(cand_cui_list)}
            cand_texts = [self.mrdef.get(c, c) for c in cand_cui_list]
            cand_embs = self.embed_batch(cand_texts, batch_size=256)
            query_embs = self.embed_batch(ambig_queries, batch_size=256)

            for pos, orig_idx in enumerate(ambig_indices):
                cands = ambig_cand_lists[pos]
                c_indices = [cui_to_idx[c] for c in cands]
                sims = (query_embs[pos : pos + 1] @ cand_embs[c_indices].T).squeeze(0)
                results[orig_idx] = cands[int(sims.argmax().item())]

        return results


class BrainKGProcessor:
    """
    4-stage automated Brain Medical Knowledge Graph preprocessing pipeline
    (Zhao, Ding, & Liu, MedIA 2026, Section 3.2.1 & Table 1):
      - Source extraction: SemMedDB (via DuckDB), ADERC (BRAT or CSV), BioRel,
        BioLORD, AGCT, and optional UMLS MRDEF definitions
      - Stage 1: Schema validation & plausibility filtering
      - Stage 2: Entity disambiguation (QuickUMLS or DuckDB MRCONSO/MRSTY + BioBERT)
                 & CUI canonicalization
      - Stage 3: Relation disambiguation (canonical schema mapping)
      - Stage 4: Contradiction removal, deduplication, and atomic Parquet export
    """

    def __init__(self, parameters: dict) -> None:
        self.parameters = parameters
        self.init()

    def init(self) -> None:
        print("Init general...")
        self._init_general()
        print("Done!")
        print("Init dataset...")
        self._init_data()
        print("Done!")

    def _init_general(self) -> None:
        general_parameters = self.parameters.get(ParameterKeys.GENERAL, {})
        self.out_dir = general_parameters.get(ParameterKeys.OUT_DIR, "data/processed/brain_kg")
        os.makedirs(self.out_dir, exist_ok=True)
        self.out_file = general_parameters.get(ParameterKeys.OUT_FILE, "brain_kg.parquet")
        self.out_path = Path(self.out_dir) / self.out_file
        self.skip = bool(general_parameters.get(ParameterKeys.SKIP, False))
        self.device = general_parameters.get(ParameterKeys.DEVICE, "cuda")

        self.min_pmid_count = int(general_parameters.get(ParameterKeys.MIN_PMID_COUNT, 2))
        self.two_hop = bool(general_parameters.get(ParameterKeys.TWO_HOP, True))
        self.use_biolord = bool(general_parameters.get(ParameterKeys.USE_BIOLORD, True))
        self.use_agct = bool(general_parameters.get(ParameterKeys.USE_AGCT, True))
        self.use_mrdef_definitions = bool(
            general_parameters.get(ParameterKeys.USE_MRDEF_DEFINITIONS, True)
        )
        max_scan = general_parameters.get(ParameterKeys.MAX_BIOLORD_SCAN, None)
        self.max_biolord_scan = int(max_scan) if max_scan is not None else None

        custom_seeds = general_parameters.get("disease_seed_cuis", None)
        self.disease_seed_cuis: set[str] = (
            set(custom_seeds) if custom_seeds is not None else set(DISEASE_SEED_CUIS)
        )
        custom_semtypes = general_parameters.get("allowed_semtypes", None)
        self.allowed_semtypes: set[str] = (
            {str(s).lower() for s in custom_semtypes}
            if custom_semtypes is not None
            else set(ALLOWED_SEMTYPES)
        )
        self.biobert_model = general_parameters.get("biobert_model", "dmis-lab/biobert-v1.1")

    def _init_data(self) -> None:
        data_parameters = self.parameters.get(ParameterKeys.DATA, {})
        self.semmeddb_path = data_parameters.get(ParameterKeys.SEMMEDDB)
        self.roi_cui_csv = data_parameters.get(ParameterKeys.ROI_CUIS)
        self.aderc_path = data_parameters.get(ParameterKeys.ADERC, None)
        self.biorel_path = data_parameters.get(ParameterKeys.BIOREL, None)
        self.agct_path = data_parameters.get(ParameterKeys.AGCT, None)
        self.quickumls_dir = data_parameters.get(ParameterKeys.QUICKUMLS_DIR, None)
        self.mrconso_path = data_parameters.get(ParameterKeys.MRCONSO, None)
        self.mrsty_path = data_parameters.get(ParameterKeys.MRSTY, None)
        self.mrdef_path = data_parameters.get(ParameterKeys.MRDEF, None)

        self.aderc_col_map = data_parameters.get("aderc_col_map", DEFAULT_ADERC_COL_MAP)
        self.biorel_col_map = data_parameters.get("biorel_col_map", DEFAULT_BIOREL_COL_MAP)

        if not self.semmeddb_path:
            raise ValueError("Missing required parameter: data.semmeddb")
        if not self.roi_cui_csv:
            raise ValueError("Missing required parameter: data.roi_cuis")

    # ------------------------------------------------------------
    # 1. Source Extractors (Table 1)
    # ------------------------------------------------------------
    def _extract_semmeddb(self, seed_cuis: set[str]) -> pd.DataFrame:
        """
        Streams SemMedDB v43 PREDICATION.csv.gz (15 columns) via DuckDB.
        Returns unified triplet columns:
          head_cui, head_text, head_semtype, relation, tail_cui, tail_text, tail_semtype, source
        """
        import duckdb

        con = duckdb.connect()
        csv_path = str(Path(self.semmeddb_path).resolve()).replace("\\", "/")
        cui_sql = ",".join(f"'{c}'" for c in sorted(seed_cuis))
        sem_sql = ",".join(f"'{s}'" for s in sorted(self.allowed_semtypes))

        base_read = f"""
            read_csv(
                '{csv_path}',
                header=FALSE,
                quote='"',
                escape='\\',
                ignore_errors=TRUE,
                columns={{
                    'PREDICATION_ID': 'VARCHAR',
                    'SENTENCE_ID': 'VARCHAR',
                    'PMID': 'VARCHAR',
                    'PREDICATE': 'VARCHAR',
                    'SUBJECT_CUI': 'VARCHAR',
                    'SUBJECT_NAME': 'VARCHAR',
                    'SUBJECT_SEMTYPE': 'VARCHAR',
                    'SUBJECT_NOVELTY': 'VARCHAR',
                    'OBJECT_CUI': 'VARCHAR',
                    'OBJECT_NAME': 'VARCHAR',
                    'OBJECT_SEMTYPE': 'VARCHAR',
                    'OBJECT_NOVELTY': 'VARCHAR',
                    'FACT_VALUE': 'VARCHAR',
                    'MOD_SCALE': 'VARCHAR',
                    'MOD_VALUE': 'VARCHAR'
                }}
            )
        """

        con.execute(
            f"""
            CREATE TEMP TABLE hop1 AS
            SELECT
                SUBJECT_CUI            AS head_cui,
                SUBJECT_NAME           AS head_text,
                LOWER(SUBJECT_SEMTYPE) AS head_semtype,
                LOWER(PREDICATE)       AS relation,
                OBJECT_CUI             AS tail_cui,
                OBJECT_NAME            AS tail_text,
                LOWER(OBJECT_SEMTYPE)  AS tail_semtype,
                COUNT(DISTINCT PMID)   AS pmid_count
            FROM {base_read}
            WHERE SUBJECT_NOVELTY = '1'
              AND OBJECT_NOVELTY = '1'
              AND LOWER(SUBJECT_SEMTYPE) IN ({sem_sql})
              AND LOWER(OBJECT_SEMTYPE)  IN ({sem_sql})
              AND (SUBJECT_CUI IN ({cui_sql}) OR OBJECT_CUI IN ({cui_sql}))
            GROUP BY 1,2,3,4,5,6,7
            HAVING COUNT(DISTINCT PMID) >= {self.min_pmid_count}
            """
        )
        hop1_cnt = con.execute("SELECT COUNT(*) FROM hop1").fetchone()[0]
        print(f"[BrainKGProcessor] SemMedDB 1-hop triplets: {hop1_cnt:,}", flush=True)

        if self.two_hop:
            con.execute(
                """
                CREATE TEMP TABLE hop1_nodes AS
                SELECT DISTINCT head_cui AS cui FROM hop1
                UNION
                SELECT DISTINCT tail_cui AS cui FROM hop1
                """
            )
            df = con.execute(
                f"""
                SELECT * FROM hop1
                UNION ALL
                SELECT
                    SUBJECT_CUI, SUBJECT_NAME, LOWER(SUBJECT_SEMTYPE),
                    LOWER(PREDICATE),
                    OBJECT_CUI, OBJECT_NAME, LOWER(OBJECT_SEMTYPE),
                    COUNT(DISTINCT PMID) AS pmid_count
                FROM {base_read}
                WHERE SUBJECT_NOVELTY = '1' AND OBJECT_NOVELTY = '1'
                  AND LOWER(SUBJECT_SEMTYPE) IN ({sem_sql})
                  AND LOWER(OBJECT_SEMTYPE)  IN ({sem_sql})
                  AND SUBJECT_CUI IN (SELECT cui FROM hop1_nodes)
                  AND OBJECT_CUI  IN (SELECT cui FROM hop1_nodes)
                GROUP BY 1,2,3,4,5,6,7
                HAVING COUNT(DISTINCT PMID) >= {max(self.min_pmid_count, 3)}
                """
            ).df()
        else:
            df = con.execute("SELECT * FROM hop1").df()

        con.close()
        df["source"] = "SemMedDB"
        return df.drop(columns=["pmid_count"], errors="ignore")

    @staticmethod
    def _extract_aderc_brat(aderc_dir: Path) -> pd.DataFrame:
        """Parses ADERC BRAT standoff `.ann` files (ignoring __MACOSX metadata)."""
        ann_files = [
            p for p in sorted(aderc_dir.rglob("*.ann"))
            if "__MACOSX" not in p.parts and not p.name.startswith("._")
        ]
        rows: list[dict] = []
        for ann in ann_files:
            entities: dict[str, tuple[str, str]] = {}
            rels: list[tuple[str, str, str]] = []
            for line in ann.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line:
                    continue
                if line.startswith("T"):
                    parts = line.split("\t")
                    if len(parts) >= 3:
                        tid = parts[0].strip()
                        etype = parts[1].split()[0].strip().lower()
                        text = parts[2].strip()
                        entities[tid] = (text, etype)
                elif line.startswith("R"):
                    parts = line.split("\t")
                    if len(parts) >= 2:
                        toks = parts[1].strip().split()
                        if len(toks) >= 3:
                            rel_name = toks[0].strip().lower()
                            if rel_name == "abbreviation_for":
                                continue
                            arg1 = toks[1].split(":", 1)[-1]
                            arg2 = toks[2].split(":", 1)[-1]
                            rels.append((rel_name, arg1, arg2))
            for rel_name, a1, a2 in rels:
                if a1 in entities and a2 in entities:
                    h_txt, h_type = entities[a1]
                    t_txt, t_type = entities[a2]
                    rows.append(
                        {
                            "head_cui": None,
                            "head_text": h_txt,
                            "head_semtype": ADERC_SEMTYPE_MAP.get(h_type, None),
                            "relation": rel_name,
                            "tail_cui": None,
                            "tail_text": t_txt,
                            "tail_semtype": ADERC_SEMTYPE_MAP.get(t_type, None),
                            "source": "ADERC",
                        }
                    )
        return pd.DataFrame(rows)

    def _extract_generic_triplets(
        self, path: str, source_name: str, col_map: dict[str, str]
    ) -> pd.DataFrame:
        """Loader for ADERC (BRAT dir or tabular) and BioRel (.parquet/.csv/.tsv/.json)."""
        p = Path(path)
        if p.is_dir():
            return self._extract_aderc_brat(p)

        if p.suffix == ".parquet":
            df = pd.read_parquet(p)
        elif p.suffix in {".json", ".jsonl"}:
            df = pd.read_json(p, lines=(p.suffix == ".jsonl"))
        else:
            sep = "\t" if p.suffix == ".tsv" else ","
            df = pd.read_csv(p, sep=sep)

        df = df.rename(columns=col_map)
        for col in ["head_cui", "head_semtype", "tail_cui", "tail_semtype"]:
            if col not in df.columns:
                df[col] = None
        df["source"] = source_name
        return df[
            [
                "head_cui", "head_text", "head_semtype", "relation",
                "tail_cui", "tail_text", "tail_semtype", "source",
            ]
        ]

    def _enrich_semtypes_from_mrsty(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fills missing head_semtype/tail_semtype for CUI-annotated sources (e.g. BioRel)."""
        if not self.mrsty_path or not Path(self.mrsty_path).exists():
            return df
        need_cuis = (
            set(df.loc[df["head_semtype"].isna() & df["head_cui"].notna(), "head_cui"].astype(str))
            | set(df.loc[df["tail_semtype"].isna() & df["tail_cui"].notna(), "tail_cui"].astype(str))
        )
        if not need_cuis:
            return df

        import duckdb

        con = duckdb.connect()
        con.register("need_cuis", pd.DataFrame({"cui": sorted(need_cuis)}))
        mrsty_sql = str(Path(self.mrsty_path).resolve()).replace("\\", "/")
        mrsty_cols = "['CUI','TUI','STN','STY','ATUI','CVF','_END']"
        sty_df = con.execute(
            f"""
            SELECT CUI AS cui, TUI AS tui
            FROM read_csv(
                '{mrsty_sql}',
                delim='|', header=FALSE, quote='', escape='', ignore_errors=TRUE,
                names={mrsty_cols}
            )
            WHERE CUI IN (SELECT cui FROM need_cuis)
            """
        ).df()
        con.close()

        sty_df["sem"] = sty_df["tui"].map(TUI_TO_SEMTYPE)
        # Prefer allowed semtypes when a CUI has multiple TUIs
        sty_df["is_allowed"] = sty_df["sem"].isin(self.allowed_semtypes).astype(int)
        cui_to_sem = (
            sty_df.sort_values("is_allowed", ascending=False)
            .drop_duplicates("cui")
            .set_index("cui")["sem"]
            .to_dict()
        )
        df = df.copy()
        m_h = df["head_semtype"].isna() & df["head_cui"].notna()
        df.loc[m_h, "head_semtype"] = df.loc[m_h, "head_cui"].map(cui_to_sem)
        m_t = df["tail_semtype"].isna() & df["tail_cui"].notna()
        df.loc[m_t, "tail_semtype"] = df.loc[m_t, "tail_cui"].map(cui_to_sem)
        return df

    def _extract_definition_tuples(
        self,
        target_cuis: set[str],
        target_names_lower: set[str],
        mrdef_dict: dict[str, str],
        canonical_cui_names: dict[str, str],
    ) -> pd.DataFrame:
        """
        Collects definition tuples from:
          1) BioLORD-Dataset (HF streaming, if authenticated)
          2) AGCT (local agct.parquet if available, else HF streaming)
          3) UMLS MRDEF.RRF (direct UMLS definitions for entities in our graph)
        """
        rows: list[dict] = []

        if self.use_biolord:
            try:
                from datasets import load_dataset

                token = os.environ.get("HF_TOKEN") or True
                ds = load_dataset(
                    "FremyCompany/BioLORD-Dataset", split="train", streaming=True, token=token
                )
                bl_cnt = 0
                for idx, ex in enumerate(ds):
                    if self.max_biolord_scan is not None and idx >= self.max_biolord_scan:
                        break
                    cui = ex.get("concept_id") or ex.get("cui")
                    name = ex.get("concept_name") or ex.get("term") or ex.get("text1")
                    defn = ex.get("definition") or ex.get("description") or ex.get("text2")
                    if not name or not defn:
                        continue
                    if (cui and cui in target_cuis) or (str(name).lower() in target_names_lower):
                        rows.append(
                            {
                                "head_cui": cui,
                                "head_text": str(name),
                                "definition": str(defn),
                                "source": "BioLORD",
                            }
                        )
                        bl_cnt += 1
                print(f"[BrainKGProcessor] BioLORD matched definitions: {bl_cnt:,}", flush=True)
            except Exception as e:
                print(
                    f"[BrainKGProcessor] WARN skipping BioLORD HF stream ({type(e).__name__}: {str(e)[:180]}). "
                    "Using UMLS MRDEF + AGCT definitions.",
                    flush=True,
                )

        if self.use_agct:
            if self.agct_path and Path(self.agct_path).exists():
                agct_df = pd.read_parquet(self.agct_path)
                agct_df = agct_df[agct_df["head_text"].str.lower().isin(target_names_lower)].copy()
                agct_df["source"] = "AGCT"
                print(
                    f"[BrainKGProcessor] AGCT (local parquet) matched definitions: {len(agct_df):,}",
                    flush=True,
                )
                rows.extend(agct_df[["head_cui", "head_text", "definition", "source"]].to_dict("records"))
            else:
                from datasets import load_dataset

                ds = load_dataset("FremyCompany/AGCT-Dataset", split="train", streaming=True)
                ag_cnt = 0
                for ex in ds:
                    name = ex.get("concept_name") or ex.get("term") or ex.get("concept")
                    defn = ex.get("definition") or ex.get("description")
                    if not name or not defn:
                        m = _AGCT_RE.match(str(ex.get("text", "")))
                        if m:
                            name, defn = m.group(1).strip(), m.group(2).strip()
                    if name and defn and str(name).lower() in target_names_lower:
                        rows.append(
                            {
                                "head_cui": None,
                                "head_text": str(name),
                                "definition": str(defn),
                                "source": "AGCT",
                            }
                        )
                        ag_cnt += 1
                print(f"[BrainKGProcessor] AGCT matched definitions: {ag_cnt:,}", flush=True)

        if self.use_mrdef_definitions and mrdef_dict:
            mrdef_cnt = 0
            for cui in sorted(target_cuis):
                defn = mrdef_dict.get(cui)
                if defn:
                    rows.append(
                        {
                            "head_cui": cui,
                            "head_text": canonical_cui_names.get(cui, cui),
                            "definition": defn,
                            "source": "UMLS_MRDEF",
                        }
                    )
                    mrdef_cnt += 1
            print(f"[BrainKGProcessor] UMLS MRDEF matched definitions: {mrdef_cnt:,}", flush=True)

        return pd.DataFrame(rows)

    @staticmethod
    def _load_umls_mrdef(mrdef_path: str) -> dict[str, str]:
        """Loads UMLS MRDEF.RRF (pipe-delimited) into a {CUI: definition} dictionary."""
        mrdef: dict[str, str] = {}
        with open(mrdef_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split("|")
                if len(parts) > 5 and parts[0] not in mrdef:
                    defn = parts[5].strip()
                    if defn:
                        mrdef[parts[0]] = defn
        return mrdef

    # ------------------------------------------------------------
    # 2. Stage 1 — Schema Validation & Plausibility Filtering
    # ------------------------------------------------------------
    def _stage1_schema_validation(self, triplets: pd.DataFrame) -> pd.DataFrame:
        df = triplets.dropna(subset=["head_text", "relation", "tail_text"]).copy()
        df["head_text"] = df["head_text"].astype(str).str.strip()
        df["tail_text"] = df["tail_text"].astype(str).str.strip()
        df["relation"] = df["relation"].astype(str).str.strip().str.lower()

        # Remove empty strings and self-loops
        df = df[
            (df["head_text"] != "")
            & (df["tail_text"] != "")
            & (df["head_text"] != df["tail_text"])
        ]

        # Enforce entity-type constraints when semtypes are available
        has_h = df["head_semtype"].notna()
        has_t = df["tail_semtype"].notna()
        valid_h = ~has_h | df["head_semtype"].isin(self.allowed_semtypes)
        valid_t = ~has_t | df["tail_semtype"].isin(self.allowed_semtypes)
        df = df[valid_h & valid_t]

        # Remove implausible relation assignments (e.g., disease --treats--> disease)
        keep = pd.Series(True, index=df.index)
        for h_types, rel, t_types in IMPLAUSIBLE_RULES:
            bad = (
                df["head_semtype"].isin(h_types)
                & (df["relation"] == rel)
                & df["tail_semtype"].isin(t_types)
            )
            keep &= ~bad
        return df[keep].reset_index(drop=True)

    # ------------------------------------------------------------
    # 3. Stage 2 — Entity Disambiguation (QuickUMLS / DuckDB MRCONSO + BioBERT)
    # ------------------------------------------------------------
    @staticmethod
    def _stage2_entity_disambiguation(
        triplets: pd.DataFrame,
        tuples: pd.DataFrame,
        disambiguator: BioBERTCUIDisambiguator | DuckDBUMLSDisambiguator | None = None,
        roi_alias_to_primary: dict[str, str] | None = None,
        roi_canonical_names: dict[str, str] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        triplets = triplets.copy()
        tuples = tuples.copy()

        if disambiguator is not None:
            for col_cui, col_txt in [("head_cui", "head_text"), ("tail_cui", "tail_text")]:
                miss = triplets[col_cui].isna()
                if miss.any():
                    pairs = [(t, None) for t in triplets.loc[miss, col_txt].tolist()]
                    triplets.loc[miss, col_cui] = disambiguator.resolve_many(pairs)
            if not tuples.empty:
                miss = tuples["head_cui"].isna()
                if miss.any():
                    pairs = list(
                        zip(
                            tuples.loc[miss, "head_text"].tolist(),
                            tuples.loc[miss, "definition"].tolist(),
                        )
                    )
                    tuples.loc[miss, "head_cui"] = disambiguator.resolve_many(pairs)

        triplets = triplets.dropna(subset=["head_cui", "tail_cui"]).copy()
        triplets = triplets[triplets["head_cui"] != triplets["tail_cui"]].copy()
        tuples = tuples.dropna(subset=["head_cui"]).copy() if not tuples.empty else tuples

        # Fold ROI alias CUIs onto each ROI's canonical primary CUI so all ROI facts unify
        if roi_alias_to_primary:
            triplets["head_cui"] = triplets["head_cui"].map(lambda c: roi_alias_to_primary.get(c, c))
            triplets["tail_cui"] = triplets["tail_cui"].map(lambda c: roi_alias_to_primary.get(c, c))
            triplets = triplets[triplets["head_cui"] != triplets["tail_cui"]].copy()
            if not tuples.empty:
                tuples["head_cui"] = tuples["head_cui"].map(lambda c: roi_alias_to_primary.get(c, c))

        # Assign one canonical name per CUI (most frequent surface form, with clean ROI names preserved)
        name_df = pd.concat(
            [
                triplets[["head_cui", "head_text"]].rename(
                    columns={"head_cui": "cui", "head_text": "name"}
                ),
                triplets[["tail_cui", "tail_text"]].rename(
                    columns={"tail_cui": "cui", "tail_text": "name"}
                ),
            ],
            ignore_index=True,
        )
        canonical_name = (
            name_df.groupby(["cui", "name"])
            .size()
            .reset_index(name="cnt")
            .sort_values("cnt", ascending=False)
            .drop_duplicates("cui")
            .set_index("cui")["name"]
            .to_dict()
        )
        if roi_canonical_names:
            canonical_name.update(roi_canonical_names)

        triplets["head_text"] = triplets["head_cui"].map(canonical_name)
        triplets["tail_text"] = triplets["tail_cui"].map(canonical_name)
        if not tuples.empty:
            tuples["head_text"] = (
                tuples["head_cui"].map(canonical_name).fillna(tuples["head_text"])
            )

        return triplets, tuples

    # ------------------------------------------------------------
    # 4. Stage 3 & Stage 4 — Relation Disambiguation & Contradiction Removal
    # ------------------------------------------------------------
    @staticmethod
    def _stage3_and_4_clean(
        triplets: pd.DataFrame,
        tuples: pd.DataFrame,
        roi_cuis: set[str],
    ) -> pd.DataFrame:
        triplets = triplets.copy()

        # Stage 3: Map equivalent predicates to canonical relation schema
        triplets["relation"] = triplets["relation"].map(
            lambda r: RELATION_CANONICAL_MAP.get(r, r)
        )

        # Stage 4a: Detect contradictory (head_cui, tail_cui) pairs (e.g., treats vs neg_treats)
        pos_triplets = triplets[~triplets["relation"].str.startswith("neg_")].copy()
        neg_triplets = triplets[triplets["relation"].str.startswith("neg_")].copy()
        neg_triplets["base_rel"] = neg_triplets["relation"].str.replace(
            r"^neg_", "", regex=True
        )

        contradictions = set(
            zip(neg_triplets["head_cui"], neg_triplets["base_rel"], neg_triplets["tail_cui"])
        )
        is_contradicted = [
            (h, r, t) in contradictions
            for h, r, t in zip(
                pos_triplets["head_cui"], pos_triplets["relation"], pos_triplets["tail_cui"]
            )
        ]
        n_contra = sum(is_contradicted)
        clean_triplets = pos_triplets[
            ~pd.Series(is_contradicted, index=pos_triplets.index)
        ].copy()

        # Stage 4b: Deduplicate consolidated triplets
        before_dedup = len(clean_triplets)
        clean_triplets = clean_triplets.drop_duplicates(
            subset=["head_cui", "relation", "tail_cui"]
        )
        print(
            f"[BrainKGProcessor] Stage 4: removed {n_contra:,} contradicted & "
            f"{before_dedup - len(clean_triplets):,} duplicate triplets",
            flush=True,
        )

        # Format into BrainKGDataset schema: (head_cui, head_text, tail_cui, right_text, kind, is_roi)
        out_triplets = pd.DataFrame(
            {
                "head_cui": clean_triplets["head_cui"],
                "head_text": clean_triplets["head_text"],
                "tail_cui": clean_triplets["tail_cui"],
                "right_text": (
                    clean_triplets["relation"].str.replace("_", " ", regex=False)
                    + " "
                    + clean_triplets["tail_text"]
                ),
                "kind": "triplet",
                "is_roi": (
                    clean_triplets["head_cui"].isin(roi_cuis)
                    | clean_triplets["tail_cui"].isin(roi_cuis)
                ),
            }
        )

        if tuples.empty:
            print(
                f"[BrainKGProcessor] Final KG (triplets only): {len(out_triplets):,} records | "
                f"{out_triplets['head_cui'].nunique():,} unique head entities | "
                f"{clean_triplets['relation'].nunique()} canonical relations",
                flush=True,
            )
            return out_triplets.reset_index(drop=True)

        clean_tuples = tuples.drop_duplicates(
            subset=["head_cui", "definition"]
        ).reset_index(drop=True)
        out_tuples = pd.DataFrame(
            {
                "head_cui": clean_tuples["head_cui"],
                "head_text": clean_tuples["head_text"],
                "tail_cui": [f"DEF_{i}" for i in range(len(clean_tuples))],
                "right_text": clean_tuples["definition"],
                "kind": "definition",
                "is_roi": clean_tuples["head_cui"].isin(roi_cuis),
            }
        )

        final_kg = pd.concat([out_triplets, out_tuples], ignore_index=True)
        n_entities = len(
            set(final_kg["head_cui"])
            | set(out_triplets["tail_cui"])
        )
        covered_rois = len(roi_cuis & (set(final_kg["head_cui"]) | set(out_triplets["tail_cui"])))
        print(
            f"[BrainKGProcessor] Final KG: {len(final_kg):,} records "
            f"({len(out_triplets):,} triplets + {len(out_tuples):,} definitions) | "
            f"{n_entities:,} unique entities | "
            f"{clean_triplets['relation'].nunique()} canonical relations | "
            f"ROI CUI coverage: {covered_rois}/{len(roi_cuis)}",
            flush=True,
        )
        return final_kg

    @staticmethod
    def _save_parquet_atomic(df: pd.DataFrame, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"
        try:
            df.to_parquet(tmp_path, index=False)
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    # ------------------------------------------------------------
    # 5. End-to-End Pipeline Entry Point
    # ------------------------------------------------------------
    def launch(self) -> pd.DataFrame:
        from dotenv import load_dotenv

        load_dotenv(".env")

        if self.skip and self.out_path.exists() and self.out_path.stat().st_size > 0:
            print(f"[BrainKGProcessor] Skipping existing KG file: {self.out_path}")
            return pd.read_parquet(self.out_path)

        roi_df = pd.read_csv(self.roi_cui_csv)
        roi_cuis = set(roi_df["cui"].dropna().astype(str))
        roi_alias_to_primary: dict[str, str] = {}
        roi_canonical_names: dict[str, str] = {}
        all_roi_seed_cuis = set(roi_cuis)

        for _, row in roi_df.iterrows():
            primary = str(row["cui"])
            if "anatomical_name" in roi_df.columns and pd.notna(row["anatomical_name"]):
                roi_canonical_names[primary] = str(row["anatomical_name"])
            if "alias_cuis" in roi_df.columns and pd.notna(row["alias_cuis"]):
                for alias in str(row["alias_cuis"]).split(";"):
                    alias = alias.strip()
                    if alias:
                        all_roi_seed_cuis.add(alias)
                        if alias not in roi_cuis:
                            roi_alias_to_primary[alias] = primary

        seed_cuis = all_roi_seed_cuis | self.disease_seed_cuis
        print(
            f"[BrainKGProcessor] Seed CUIs: {len(roi_cuis)} primary ROIs "
            f"({len(all_roi_seed_cuis)} with aliases) + {len(self.disease_seed_cuis)} disease seeds "
            f"= {len(seed_cuis)} total",
            flush=True,
        )

        # 1. Extract triplets
        print("[BrainKGProcessor] Extracting SemMedDB subgraph via DuckDB...", flush=True)
        semmed_df = self._extract_semmeddb(seed_cuis=seed_cuis)
        print(f"[BrainKGProcessor] SemMedDB total rows: {len(semmed_df):,}", flush=True)
        parts = [semmed_df]

        if self.aderc_path:
            print(f"[BrainKGProcessor] Loading ADERC from {self.aderc_path}...", flush=True)
            aderc_df = self._extract_generic_triplets(self.aderc_path, "ADERC", self.aderc_col_map)
            print(f"[BrainKGProcessor] ADERC rows: {len(aderc_df):,}", flush=True)
            parts.append(aderc_df)

        if self.biorel_path:
            print(f"[BrainKGProcessor] Loading BioRel from {self.biorel_path}...", flush=True)
            biorel_df = self._extract_generic_triplets(self.biorel_path, "BioRel", self.biorel_col_map)
            biorel_df = self._enrich_semtypes_from_mrsty(biorel_df)
            print(f"[BrainKGProcessor] BioRel rows: {len(biorel_df):,}", flush=True)
            parts.append(biorel_df)

        raw_triplets = pd.concat(parts, ignore_index=True)
        print(f"[BrainKGProcessor] Raw extracted triplets: {len(raw_triplets):,}", flush=True)

        # 2. Stage 1: Schema validation & plausibility filtering
        val_triplets = self._stage1_schema_validation(raw_triplets)
        print(f"[BrainKGProcessor] After Stage 1 schema validation: {len(val_triplets):,}", flush=True)

        # 3. Load MRDEF and extract definition tuples matching graph entities
        mrdef_dict = self._load_umls_mrdef(self.mrdef_path) if self.mrdef_path else {}
        target_cuis = (
            set(val_triplets["head_cui"].dropna().astype(str))
            | set(val_triplets["tail_cui"].dropna().astype(str))
            | all_roi_seed_cuis
        )
        target_names = (
            set(val_triplets["head_text"].str.lower())
            | set(val_triplets["tail_text"].str.lower())
            | {n.lower() for n in roi_canonical_names.values()}
        )
        # Quick canonical name map for MRDEF fallback labels
        quick_names = dict(roi_canonical_names)
        for cui_col, txt_col in [("head_cui", "head_text"), ("tail_cui", "tail_text")]:
            sub = val_triplets[[cui_col, txt_col]].dropna().drop_duplicates(cui_col)
            for c, t in zip(sub[cui_col], sub[txt_col]):
                quick_names.setdefault(str(c), str(t))

        if self.use_biolord or self.use_agct or self.use_mrdef_definitions:
            print("[BrainKGProcessor] Extracting definition tuples...", flush=True)
            raw_tuples = self._extract_definition_tuples(
                target_cuis=target_cuis,
                target_names_lower=target_names,
                mrdef_dict=mrdef_dict,
                canonical_cui_names=quick_names,
            )
        else:
            raw_tuples = pd.DataFrame()
        print(f"[BrainKGProcessor] Raw matched definition tuples: {len(raw_tuples):,}", flush=True)

        # 4. Stage 2: Entity disambiguation (CUI canonicalization)
        disamb: BioBERTCUIDisambiguator | DuckDBUMLSDisambiguator | None = None
        if self.quickumls_dir and Path(self.quickumls_dir).exists():
            print(f"[BrainKGProcessor] Using QuickUMLS + BioBERT disambiguator ({self.quickumls_dir})", flush=True)
            disamb = BioBERTCUIDisambiguator(
                quickumls_dir=self.quickumls_dir,
                umls_mrdef_dict=mrdef_dict,
                device=self.device,
                model_name=self.biobert_model,
            )
        elif self.mrconso_path and self.mrsty_path:
            print("[BrainKGProcessor] Using DuckDB UMLS MRCONSO/MRSTY + BioBERT disambiguator", flush=True)
            disamb = DuckDBUMLSDisambiguator(
                mrconso_path=self.mrconso_path,
                mrsty_path=self.mrsty_path,
                umls_mrdef_dict=mrdef_dict,
                allowed_semtypes=self.allowed_semtypes,
                device=self.device,
                model_name=self.biobert_model,
            )

        canon_triplets, canon_tuples = self._stage2_entity_disambiguation(
            val_triplets,
            raw_tuples,
            disamb,
            roi_alias_to_primary=roi_alias_to_primary,
            roi_canonical_names=roi_canonical_names,
        )

        # 5. Stage 3 & 4: Relation canonicalization, contradiction removal, deduplication
        final_kg = self._stage3_and_4_clean(canon_triplets, canon_tuples, roi_cuis=roi_cuis)
        self._save_parquet_atomic(final_kg, self.out_path)
        print(f"[BrainKGProcessor] Saved KG dataset to {self.out_path.resolve()}", flush=True)
        return final_kg

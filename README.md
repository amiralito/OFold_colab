# OFold on Colab

Two Google Colab notebooks and a helper script for running [OFold](https://github.com/OTeam-AI4S/OFold)
(Valhalla Technology, AlphaFold3-class biomolecular structure predictor with Geometric MoE) end-to-end
on Colab, with optional pure-Triton acceleration from [OOps](https://github.com/OTeam-AI4S/OOps) and
built-in **ColabFold MMseqs2 MSA search** so **no local sequence databases** are needed. Built around
protein–protein and effector–NLR / resistosome work, but nothing here is plant-specific — it handles
any complex OFold supports (proteins, DNA, RNA, ligands, ions, modified/cyclic peptides, and
constrained or antibody–antigen assemblies).

Everything runs from forms (code is collapsed by default), predictions and the SHA-256 MSA cache
persist to Google Drive, and OFold's native dense PAE, PDE, and `contact_probs` matrices wire directly
into **ipSAE** interface scoring, PAE export + auto-generated `.cxc` scripts for **ChimeraX**,
multi-chain interface contact tables, and an interactive **MolView** model browser.

## Contents

| File | What it is |
| --- | --- |
| `ofold_single.ipynb` | One complex at a time, with full per-model inspection (3D view, pLDDT, multi-chain contacts, PAE/PDE, ipSAE). |
| `ofold_batch.ipynb`  | Many complexes in one pass (single checkpoint load, resumable), with aggregate tables (confidence, per-job seed means, ipSAE, interface contacts). |
| `make_ofold_batch.py` | Generates native OFold batch-input JSON(s) from FASTA files for common screen designs (works with `ofold_batch.ipynb` and local `ofold pred`). |

## Open in Colab

[![Single](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amiralito/OFold_Colab/blob/main/ofold_single.ipynb) &nbsp;**single prediction**

[![Batch](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amiralito/OFold_Colab/blob/main/ofold_batch.ipynb) &nbsp;**batch predictions**

## Requirements

- **Python ≥ 3.12** (the current Colab default; required by OFold and `biotite>=2`).
- **A Colab GPU runtime** (practical limits with `sample_chunk_size=1` and `OOps` on L4 / A100 / H100):
  - **T4 (15 GB, `sm_75`):** ~250–350 tokens (`fp16` / domain-split FP16+FP32, without `OOps`).
  - **L4 (24 GB, `sm_89`):** ~600–750 tokens (with `OOps` `sm89` kernels).
  - **A100 (40 GB, `sm_80`):** ~1,000–1,200 tokens (with `OOps` `sm80` kernels).
  - **A100 80 GB / H100 (`sm_80`/`sm_90`):** ~1,500–1,700 tokens (with `OOps`).
- **Google Drive** (optional but recommended — outputs, the SHA-256 MSA cache in `OFOLD_SEARCH_CACHE`, and optionally checkpoints + CCD cache survive disconnects).
- **Nothing to install locally;** Cell **2** installs [`OTeam-AI4S/OFold`](https://github.com/OTeam-AI4S/OFold) and (on `sm_80+` GPUs) [`OTeam-AI4S/OOps`](https://github.com/OTeam-AI4S/OOps) directly from GitHub alongside `molview` and `gemmi`.
  - *PyPI note:* `oteam-ofold` is not yet published on PyPI (and `ooperators` on PyPI is an empty placeholder), so packages are installed from GitHub. **Never run `pip install ofold`** — that installs an unrelated stub package on PyPI.

### Checkpoints & precision

All three official OFold checkpoints on Hugging Face are **ungated** (no `HF_TOKEN` required; **~9.8 GB / 9.16 GiB** each, 2.46B total / 536M active MoE parameters):

| Alias | Hugging Face repo | Notes |
| --- | --- | --- |
| `high` *(default)* | `oteam/ofold-high` | Best general-purpose biomolecular predictor. |
| `high-constraint` | `oteam/ofold-high-constraint` | Supports learned trunk `SITE`/`CONTACT` (≤ 4.5 Å) interaction constraints; recommended for Ab–Ag and epitope/paratope-guided complexes. |
| `medium` | `oteam/ofold-medium` | Earlier / mid-training checkpoint. |

- **Drive storage (`cache_weights_on_drive`):** Each cached checkpoint takes **~9.8 GB** on Google Drive (free Drive accounts have 15 GB total). Set `cache_weights_on_drive = False` in Cell **3** to store weights on ephemeral Colab disk (`/content/ofold_cache`) while keeping MSAs (`OFOLD_SEARCH_CACHE`) and all outputs on Drive.
- **Precision (`auto_split`, default):** Domain-split mixed precision puts the trunk (`pairformer_stack`, `msa_trunk`, `template_embedder`, embeddings) in BF16 on `sm_80+` GPUs (or FP16 on T4 `sm_75`) while keeping the coordinate denoiser and confidence heads in **FP32** (**6.40 GiB** weights vs 9.16 GiB full FP32). This avoids the BF16 coordinate quantization error documented in §3.4 of the OFold Technical Report while fitting comfortably on Colab GPUs. `fp32_bf16_autocast`, uniform `bf16`/`fp16`, and `fp32` are also selectable in Cell **5**.

---

## Single notebook — `ofold_single.ipynb`

Predict and inspect one complex.

1. **1–3c** Setup: GPU & Python (≥ 3.12) check, GitHub install (`OFold`, conditional `OOps` on `sm_80+`, `molview`, `gemmi`, automatic Blackwell `sm_120+` cu128 torch + `2c` fallback), Drive + cache directories (`cache_weights_on_drive`), helpers, *(optional)* checkpoint / CCD / `pdb_seqres` pre-fetch.
2. **4a–4f** Pick one input form:
   - `4a` monomer (76-aa ubiquitin smoke-test default)
   - `4b` multimer (up to 4 distinct chains + copies)
   - `4c` homomer (one sequence, `N` copies)
   - `4d` protein + ligand (+ optional ion)
   - `4e` mixed / DNA / RNA / cyclic peptides (`token_bonds`) / constraints (`constraints` & `interaction_constraints`)
   - `4f` custom input file (native OFold JSON/JSONL, AF3/Protenix JSON, Boltz YAML, FASTA, mmCIF/PDB)
3. **5** Run settings: checkpoint, seeds, samples per seed, recycles, sampling steps, `sample_chunk_size`, precision (`auto_split` default), MSA & template toggles.
4. **6** Protein MSA search (ColabFold MMseqs2 API, SHA-256 cached in `OFOLD_SEARCH_CACHE`) + OFold inference (native dense PAE, PDE, and `contact_probs` are written directly to `.matrices.npz` — no monkey-patch needed).
5. **7** Rank predictions by `ranking_score` (and interaction-constraint satisfaction when constraints are used).
6. **8** **MolView** 3D viewer — dropdowns to pick any model, colored by pLDDT, with its per-model scores (with `py3Dmol` / ChimeraX fallback).
7. **9 / 9b** Per-residue pLDDT + `chain_pair_complex_iptm` plot (saved PNG); multi-chain interface contacts with cross-seed recurrence (enriched with native `contact_probs` & `pde` + CSV).
8. **9c / 9d** PAE/PDE export (ChimeraX/ipSAE `pae_<cifstem>.npz`, per-token chain-boundary heatmap PNG, optional ColabFold `.json`, auto-generated ChimeraX `.cxc` script) and **ipSAE** interface scores (Dunbrack, Boltz mode).
9. **10 / 10b** Zip / `tar.gz` download (`everything` or `essentials`) & re-analyzable dated archive (`OUT_DIR/_archive/<STAMP>/`).

## Batch notebook — `ofold_batch.ipynb`

Predict and analyze many complexes in a single model load; protein MSAs are cached by SHA-256 in
`OFOLD_SEARCH_CACHE` and reused across jobs, batches, and sessions.

1. **1–3c** Setup (same as Single; Cell **3** adds `RESUME_RUN` to reopen an existing run folder).
2. **5** Run settings (same as Single, plus `skip_done` and `stop_on_error`).
3. **B1** Load batch input(s) via upload, Drive path, or glob (built with `make_ofold_batch.py`, or AF3/Protenix JSON / Boltz YAML).
4. **B2** Deduplicated protein MSA + single-load resumable batch inference over all jobs.
5. **B3** Batch summary (`batch_summary.csv` — best sample per job, ranked by `ipTM` for multimers or `ranking_score` for monomers).
6. **B4** Master confidence tables — every model in the batch (`batch_confidence_all_models.csv`) + best-per-job CSV (`batch_confidence_best_per_job.csv`).
7. **B5** PAE/PDE export — best per seed (ChimeraX/ipSAE `.npz`, per-token chain-boundary heatmap PNG, optional ColabFold `.json`, auto-generated `.cxc` script).
8. **B6** **ipSAE** interface scores (all chain pairs + `Type == max` best-per-job CSV, with staged pLDDT and chain-pair ipTM).
9. **B7** Per-job means across seeds (`batch_perjob_seed_means.csv` — pTM / ipTM / symmetric max `ipSAE` & directional `ipSAE_min` mean ± std + clash count) + 300-dpi top-hits summary plot.
10. **B8** **MolView** 3D viewer across all jobs.
11. **B9** Interface contacts across all chain pairs — one table per job + combined CSV.
12. **10 / 10b** Zip / `tar.gz` download & re-analyzable dated archive.

---

## `make_ofold_batch.py`

Pure Python standard-library CLI that builds valid **native OFold JSON arrays** (`[{"name": ..., "entities": [...]}, ...]`) from FASTA files for common screen designs. The emitted JSON files have no non-standard top-level keys, so they work directly in both `ofold_batch.ipynb` (**B1**) and local/HPC `ofold pred -i <file>.json -m high`.

```bash
# one job per sequence (monomers)
python make_ofold_batch.py monomer   --fasta seqs.fasta -o batch_inputs

# homo-oligomer: each sequence as an N-mer (e.g. a hexameric resistosome cap)
python make_ofold_batch.py homomer   --fasta nlrs.fasta --copies 6 -o batch_inputs

# every effector x NLR pair (cartesian product of two FASTAs)
python make_ofold_batch.py all_pairs --fasta_a effectors.fasta --fasta_b nlrs.fasta -o batch_inputs

# explicit pairs from a TSV/CSV (columns: idA, idB; sequences pulled from the FASTAs)
python make_ofold_batch.py pairs     --pairs pairs.tsv --fasta_a effectors.fasta --fasta_b nlrs.fasta -o batch_inputs
```

**Modes**

| Mode | Builds | Needs |
| --- | --- | --- |
| `monomer`   | one job per sequence | `--fasta` |
| `homomer`   | each sequence as a `--copies` N-mer | `--fasta --copies` |
| `all_pairs` | cartesian product of two FASTAs (or all within-set pairs of one) | `--fasta_a [--fasta_b]` |
| `pairs`     | explicit `idA,idB` rows from a TSV/CSV | `--pairs --fasta_a [--fasta_b]` |

**Common options** (applied to every job)

- `--ligand SPEC` — a CCD code (`CCD_ATP` or bare code with `--ligand_type ccd`) or SMILES string (`--ligand_type {auto,ccd,smiles}`, default `auto`); `--ligand_copies N`
- `--ion MG` — a bare CCD ion code (e.g. `MG`, `ZN`, `NA`; accidental `CCD_` prefix is stripped); `--ion_copies N`
- `--dna SEQ` / `--dna_copies N` and `--rna SEQ` / `--rna_copies N` — attach DNA or RNA chains to every job
- `--constraints FILE` — attach a TFG distance/interface restraints JSON (supported by all checkpoints)
- `--interaction_constraints FILE` — attach a learned trunk `SITE`/`CONTACT` constraints JSON (for `high-constraint`)
- `--copies_a` / `--copies_b` — copy number per partner in `all_pairs` / `pairs`
- `--include_self` — in single-FASTA `all_pairs`, also pair each sequence with itself
- `--seeds 101,102,103` — validated, deduplicated, recorded in the manifest CSV, and printed in the ready-to-run `ofold pred -s ...` command (kept out of JSON records so `ofold pred` never rejects unknown keys)
- `--chunk 50` — split a large screen into runnable files (`batch_001.json`, `batch_002.json`, …)
- `-o` / `--out_dir`, `--name` — output directory and base filename

Each run also writes `<name>_manifest.csv` (`json_file`, `job_name`, `n_entities`, `n_chains`, `est_tokens`, plus `seeds` when given) so you can check GPU token budgets before uploading to Colab. Chain IDs are assigned sequentially (`A..Z`, `AA`, `AB`, …) to avoid 26-chain collisions, sequences are validated (trailing `*` stop codons and `-` gaps are stripped), duplicate FASTA IDs raise an error instead of silently overwriting, header rows in `--pairs` are auto-skipped, and job names are sanitized and strictly deduplicated.

---

## Outputs

Per run (under `OUT_DIR/run_<YYYYMMDD_HHMMSS>_<name>/`):

- `model_used.txt`, `run_config.json`, `predictions.jsonl` (and `failed_jobs.jsonl` if any jobs fail)
- `<job>/structures/000000/<seed>-<sample>.{cif,confidence.json,matrices.npz}` — predicted mmCIF (B-factors = per-atom pLDDT 0–100), scalar/chain/chain-pair confidence summary, and native dense `pae`, `pde`, and `contact_probs` matrices (plus `.constraints.json` / `.interaction_constraints.json` when constraints are supplied, and `<job>_plddt_interface.png` from Single Cell **9**)
- `<job>/structures/000000/pae/` — `pae_<cifstem>.npz` (per-token, ChimeraX ≥1.10 + ipSAE), `<job>_<seed>_pae.png` heatmap, `<job>_<seed>_chimerax.cxc` viewer script, ipSAE `.txt`/`.pml` outputs, and optional `<job>_<seed>_pde.png` heatmap & residue-collapsed ColabFold `<job>_<seed>_pae.json`
- `_pae/` — consolidated float16 PAE `.npz` files across the run
- `batch_summary.csv`, `batch_confidence_all_models.csv`, `batch_confidence_best_per_job.csv` *(batch)*
- `batch_perjob_seed_means.csv`, `batch_ranking_summary.png` *(batch — pTM / ipTM / symmetric max `ipSAE` & directional `ipSAE_min` mean ± std + clash counts across seeds)*
- `ipsae_all_chain_pairs.csv`, `ipsae_best_per_job.csv`
- `interface_contacts_all_jobs.csv` (+ per-job `<job>/interface_contacts.csv`)

**Viewing PAE in ChimeraX** (≥1.10, ligand-safe):

Unzip the downloaded run and double-click `<job>_<seed>_chimerax.cxc` inside `<job>/structures/000000/pae/` (uses relative paths to open `../<seed>-<sample>.cif`, color by AlphaFold pLDDT B-factors, and attach `pae_<cifstem>.npz`), or from `<job>/structures/000000/` run manually in ChimeraX:
```
open <seed>-<sample>.cif
color bfactor #1 palette alphafold
open pae/pae_<cifstem>.npz structure #1
```
For older ChimeraX versions, tick `export_colabfold_json` in Cell `9c` / `B5` and open `pae/<job>_<seed>_pae.json` with `format pae`.

---

## Notes & tips

- **Native dense PAE, PDE & `contact_probs`.** OFold saves token-pair `pae` (Å), `pde` (Å), and `contact_probs` (`P(d < 8 Å)`) directly into `<seed>-<sample>.matrices.npz` alongside exact token-to-chain axes in `.confidence.json`, so no runtime monkey-patch cell is needed.
- **MSA & mixed protein + RNA/DNA complexes.** Protein chains (≥ 5 aa) use OFold's built-in ColabFold MMseqs2 client (`api.colabfold.com`, paired + unpaired, SHA-256 cached in `OFOLD_SEARCH_CACHE` with a 10 s poll interval). Unlike bare `ofold pred` (which fails on RNA/DNA chains unless ~19.2 GiB of local RNA databases are present), the notebooks search protein chains only and fall back cleanly to query-only MSAs for RNA/DNA chains.
- **Optional structural templates.** Off by default (`use_templates = False`) for fast zero-apt-install runs. Enabling it installs `hmmer` and `kalign` and downloads only wwPDB `pdb_seqres` (~69 MB) — never the 19.2 GiB RNA databases pulled by `ofold download --databases`.
- **Constraints & 0-based indexing.** TFG distance/interface restraints (`constraints`) work on all three checkpoints; learned trunk `SITE`/`CONTACT` (≤ 4.5 Å) conditioning (`interaction_constraints`) requires `high-constraint` and is recommended for Ab–Ag complexes. Native OFold JSON uses **0-based** residue indices (external AF3/Protenix/Boltz files use 1-based indexing and are converted automatically).
- **Blackwell GPUs (`sm_120+`).** Cell **2** detects `sm_120+` without importing `torch` in the kernel and automatically installs nightly cu128 PyTorch in a subprocess (Cell **2c** is kept as a manual fallback). An **A100** or **L4** needs none of this.
- **PAE is per-token.** Standard polymer residues are 1 token each; ligands and modified residues are 1 token per heavy atom. Both PAE heatmap chain dividers and the Boltz-mode `pae_<cifstem>.npz` export follow per-token indexing (optional ColabFold JSON export collapses multi-atom residues/ligands for older ChimeraX).
- **ipSAE** runs in Boltz mode (`.npz` + `.cif`) with staged `plddt_model.npz` and `confidence_model.json` so `pDockQ`, `pDockQ2`, and `ipTM_af` are computed accurately (default cutoffs 10/10). `ipsae.py` safely masks out ligand/ion tokens and evaluates **polymer–polymer** interfaces only (monomers and single-protein + ligand runs produce no pair rows).

## Built on

- **OFold** — Valhalla Technology (2026), [*OFold: Scaling and Balancing Biomolecular Structure Prediction with Geometric MoE*](https://github.com/OTeam-AI4S/OFold/blob/main/report/OFold-Technical-Report.pdf) · <https://github.com/OTeam-AI4S/OFold> *(code and weights: AGPL-3.0-or-later)*
- **OOps** — Valhalla Technology · <https://github.com/OTeam-AI4S/OOps> *(AGPL-3.0-or-later)*
- **ColabFold MSA server** — Mirdita et al., *Nat. Methods* (2022)
- **ipSAE** — Dunbrack, *bioRxiv* (2025) · <https://github.com/DunbrackLab/IPSAE>
- **MolView** — Steven Yu · <https://github.com/54yyyu/molview>
- **UCSF ChimeraX** — Pettersen et al., *Protein Sci.* (2021)

## License

MIT — see [LICENSE](LICENSE) for this Colab notebook and wrapper repository. Upstream **OFold** and
**OOps** code and model weights (`oteam/ofold-*`) are licensed under **AGPL-3.0-or-later** (GNU Affero
General Public License v3.0 or later), and the other bundled tools (ColabFold, ipSAE, MolView,
ChimeraX) keep their own licenses; please cite them and follow their license terms if you use this in
published or distributed work.

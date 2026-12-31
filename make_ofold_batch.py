#!/usr/bin/env python3
"""Generate OFold native batch input JSON(s) and manifest CSV.

An OFold batch input file is a top-level JSON array of native case objects
(`[{"name": ..., "entities": [...]}, ...]`). Emitted files work seamlessly both
in `ofold_batch.ipynb` (cell B1) and directly with local/HPC `ofold pred`.

Examples
--------
# one job per sequence (monomers)
python make_ofold_batch.py monomer --fasta seqs.fasta -o batch_inputs

# homo-oligomer: each sequence as an N-mer (e.g. a hexameric resistosome cap)
python make_ofold_batch.py homomer --fasta nlrs.fasta --copies 6 -o batch_inputs

# every effector x NLR pair (cartesian product of two FASTAs)
python make_ofold_batch.py all_pairs --fasta_a effectors.fasta --fasta_b nlrs.fasta -o batch_inputs

# explicit pairs from a TSV/CSV (columns: idA,idB) with sequences pulled from the FASTAs
python make_ofold_batch.py pairs --pairs pairs.tsv --fasta_a effectors.fasta --fasta_b nlrs.fasta -o batch_inputs

Optional add-ons applied to every job:
  --ligand CCD_ATP           (or SMILES; see --ligand_type auto|ccd|smiles)
  --ion MG                   (bare CCD code; accidental CCD_ prefix stripped)
  --dna GATCCTAGCTAG         (DNA chain; validates ACGTIN)
  --rna GGGCAAGGUUCG         (RNA chain; validates ACGUIN)
  --constraints tfg.json     (TFG distance/interface restraints; all checkpoints)
  --interaction_constraints abag.json  (trunk SITE/CONTACT; requires high-constraint)
  --seeds 101,102,103        (recorded in manifest CSV & `ofold pred -s`, never injected into JSON)

Split a big screen into runnable chunks:
  --chunk 50                 (writes batch_001.json, batch_002.json, ...)

Manifest (`<name>_manifest.csv`) columns:
  json_file, job_name, n_entities, n_chains, est_tokens [, seeds]
  `est_tokens` sums polymer residue lengths + estimated ligand/ion heavy-atom tokens
  (SMILES counted heuristically by non-H atoms; CCD uses known heavy-atom counts for
  common ligands/ions and a lower-bound estimate of 1 for unlisted CCD codes).
"""
import argparse
import copy
import csv
import json
import os
import re
import string
import sys
from itertools import product

_SAN = re.compile(r'[^A-Za-z0-9_.-]+')
# Exact OFold polymer alphabets (verified against ofold/chemistry/construction.py):
# protein = 20 standard AAs + U (SEC), O (PYL), X (UNK); ambiguous B/Z/J are rejected by OFold.
_AA_OK = set('ACDEFGHIKLMNPQRSTVWYUOX')
_AA_AMBIG = set('BZJ')
_DNA_OK = set('ACGTIN')
_RNA_OK = set('ACGUIN')

_CCD_RE = re.compile(r'^[A-Z0-9]{1,5}$')
_SMILES_HINT_CHARS = set('=()[]#@/\\+-')
_SMILES_ATOM_RE = re.compile(r'\[([^\]]+)\]|(Cl|Br|[BCNOPSFIbcnops])')

# Known heavy-atom counts for common wwPDB CCD ligands & ions (unlisted CCD codes estimate >= 1).
_KNOWN_CCD_HEAVY_ATOMS = {
    # Single-atom ions
    'AG': 1, 'AL': 1, 'AU': 1, 'BA': 1, 'BR': 1, 'CA': 1, 'CD': 1, 'CL': 1,
    'CO': 1, 'CS': 1, 'CU': 1, 'CU1': 1, 'FE': 1, 'FE2': 1, 'GD': 1, 'HG': 1,
    'IOD': 1, 'K': 1, 'LI': 1, 'MG': 1, 'MN': 1, 'NA': 1, 'NI': 1, 'PB': 1,
    'PT': 1, 'RB': 1, 'SM': 1, 'SR': 1, 'YB': 1, 'ZN': 1,
    # Common nucleotides, cofactors, lipids, glycans, buffers, clusters
    'ACO': 51, 'ADP': 27, 'AMP': 23, 'ANP': 31, 'ATP': 31, 'BCL': 66,
    'BMA': 12, 'BTN': 16, 'CIT': 13, 'CLA': 65, 'CLR': 28, 'COA': 48,
    'DMS': 4, 'EDO': 4, 'F3S': 7, 'FAD': 53, 'FES': 4, 'FMN': 31, 'FUC': 11,
    'GAL': 12, 'GDP': 28, 'GLC': 12, 'GMP': 24, 'GNP': 32, 'GOL': 6,
    'GTP': 32, 'HEC': 43, 'HEM': 43, 'IHP': 36, 'MAN': 12, 'MES': 12,
    'MYR': 16, 'NAD': 44, 'NAG': 15, 'NAP': 48, 'OLA': 20, 'PEG': 7,
    'PLM': 18, 'PLP': 16, 'PO4': 5, 'RET': 21, 'SAH': 26, 'SAM': 27,
    'SF4': 8, 'SIA': 21, 'SO4': 5, 'STE': 20, 'TPP': 26, 'TRS': 8,
}


def chain_letters():
    """Yield spreadsheet-style chain IDs: A..Z, AA..ZZ, AAA... (never collides)."""
    letters = string.ascii_uppercase
    length = 1
    while True:
        for tup in product(letters, repeat=length):
            yield ''.join(tup)
        length += 1


def alloc_ids(id_gen, count):
    """Allocate a single chain ID string (count==1) or list of unique IDs (count>1)."""
    count = int(count)
    if count == 1:
        return next(id_gen)
    return [next(id_gen) for _ in range(count)]


def clean_seq(s, label='', kind='protein'):
    seq = re.sub(r'\s+', '', s).upper().replace('-', '')
    if kind == 'protein':
        seq = seq.rstrip('*')
    if not seq:
        sys.exit(f'Empty {kind} sequence for "{label}".')
    if kind == 'protein':
        bad = sorted(set(seq) - _AA_OK)
        if bad:
            extra = ''
            if set(bad) & _AA_AMBIG:
                extra = (
                    ' (OFold accepts the 20 standard amino acids plus U, O, X; '
                    'replace ambiguous B/Z/J with X or a resolved residue)'
                )
            sys.exit(f'Invalid amino-acid character(s) {bad} in sequence "{label}"{extra}.')
    elif kind == 'dna':
        bad = sorted(set(seq) - _DNA_OK)
        if bad:
            sys.exit(f'Invalid DNA character(s) {bad} in "{label}" (allowed: A, C, G, T, I, N).')
    elif kind == 'rna':
        bad = sorted(set(seq) - _RNA_OK)
        if bad:
            sys.exit(f'Invalid RNA character(s) {bad} in "{label}" (allowed: A, C, G, U, I, N).')
    else:
        sys.exit(f'Unknown sequence kind "{kind}".')
    return seq


def read_fasta(path):
    seqs, name, buf = {}, None, []
    try:
        fh = open(path, encoding='utf-8-sig')
    except OSError as exc:
        sys.exit(f'Cannot open FASTA file "{path}": {exc}')
    with fh as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith('>'):
                if name is not None:
                    seqs[name] = clean_seq(''.join(buf), name, kind='protein')
                tokens = line[1:].split()
                if not tokens:
                    sys.exit(f'{path}:{lineno}: empty FASTA header ">".')
                name = tokens[0]          # first whitespace-delimited token
                if name in seqs:
                    sys.exit(
                        f'{path}:{lineno}: duplicate FASTA ID "{name}" '
                        '(rename entries so first whitespace-delimited tokens are unique).'
                    )
                buf = []
            else:
                if name is None:
                    sys.exit(f'{path}:{lineno}: sequence data before any ">" FASTA header.')
                buf.append(line)
    if name is not None:
        seqs[name] = clean_seq(''.join(buf), name, kind='protein')
    if not seqs:
        sys.exit(f'No sequences parsed from {path}')
    return seqs


def sanitize(s):
    out = _SAN.sub('_', str(s).strip()).strip('._')
    while '..' in out:
        out = out.replace('..', '_')
    return out.strip('._') or 'job'


def resolve_ligand(spec, ligand_type='auto'):
    """Resolve --ligand into ('ccd', CODE) or ('smiles', SMILES) per --ligand_type."""
    raw = spec.strip()
    if not raw:
        sys.exit('--ligand must be nonempty.')
    if raw.upper().startswith('FILE_'):
        sys.exit(
            f'Unsupported --ligand "{raw}": OFold native recipes do not accept FILE_ SDF/MOL2 paths. '
            'Pass a SMILES string (--ligand_type smiles) or a wwPDB CCD code (--ligand CCD_XXX).'
        )

    if ligand_type == 'ccd':
        code = raw.upper()
        if code.startswith('CCD_'):
            code = code[4:]
        if not _CCD_RE.fullmatch(code):
            sys.exit(
                f'Invalid CCD code "{raw}" for --ligand_type ccd '
                '(expected 1-5 uppercase alphanumeric characters, e.g. ATP, HEM, OLA).'
            )
        return ('ccd', code)

    if ligand_type == 'smiles':
        if any(ch.isspace() for ch in raw):
            sys.exit(f'Invalid SMILES string "{raw}": contains whitespace.')
        return ('smiles', raw)

    # ligand_type == 'auto'
    if raw.upper().startswith('CCD_'):
        code = raw[4:].strip().upper()
        if not _CCD_RE.fullmatch(code):
            sys.exit(
                f'Invalid CCD code "{raw}" after stripping "CCD_" prefix '
                '(expected 1-5 uppercase alphanumeric characters).'
            )
        print(
            f'Note: interpreting --ligand "{raw}" as CCD code "{code}" (stripped "CCD_" prefix).',
            file=sys.stderr,
        )
        return ('ccd', code)

    if any(ch.isspace() for ch in raw):
        sys.exit(f'Invalid --ligand "{raw}": contains whitespace.')

    has_smiles_syntax = any(ch in _SMILES_HINT_CHARS for ch in raw) or any('a' <= ch <= 'z' for ch in raw)
    if has_smiles_syntax:
        print(
            f'Note: interpreting --ligand "{raw}" as SMILES '
            '(pass --ligand_type ccd|smiles to override).',
            file=sys.stderr,
        )
        return ('smiles', raw)

    if _CCD_RE.fullmatch(raw):
        print(
            f'Note: interpreting --ligand "{raw}" as CCD code "{raw}" '
            '(pass --ligand_type smiles if this is a SMILES string).',
            file=sys.stderr,
        )
        return ('ccd', raw)

    print(
        f'Note: interpreting --ligand "{raw}" as SMILES '
        '(not a 1-5 char uppercase CCD code; pass --ligand_type ccd|smiles to override).',
        file=sys.stderr,
    )
    return ('smiles', raw)


def resolve_ion(code):
    """Normalize --ion to a bare uppercase wwPDB CCD code (stripping accidental CCD_ prefix)."""
    raw = code.strip().upper()
    if not raw:
        sys.exit('--ion must be nonempty.')
    if raw.startswith('CCD_'):
        stripped = raw[4:]
        print(
            f'Note: stripping "CCD_" prefix from --ion "{raw}" -> "{stripped}" '
            '(OFold ions use bare CCD codes).',
            file=sys.stderr,
        )
        raw = stripped
    if not _CCD_RE.fullmatch(raw):
        sys.exit(
            f'Invalid --ion CCD code "{code}" '
            '(expected 1-5 uppercase alphanumeric characters, e.g. MG, ZN, CA, NA).'
        )
    return raw


def load_tfg_constraints(path):
    """Load and validate an OFold TFG constraints JSON file for inline embedding."""
    try:
        with open(path, encoding='utf-8-sig') as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        sys.exit(f'Cannot read --constraints JSON "{path}": {exc}')

    if isinstance(data, list):
        for idx, item in enumerate(data):
            if not isinstance(item, dict) or 'first' not in item or 'second' not in item:
                sys.exit(f'--constraints "{path}": list entry {idx} must be an object with "first" and "second".')
        return data

    if isinstance(data, dict):
        unknown = sorted(set(data) - {'contacts', 'interfaces'})
        if unknown:
            sys.exit(
                f'--constraints "{path}": unknown top-level key(s) {unknown} '
                '(expected "contacts" and/or "interfaces").'
            )
        if 'contacts' not in data and 'interfaces' not in data:
            sys.exit(f'--constraints "{path}": must contain "contacts" and/or "interfaces".')
        if 'contacts' in data and not isinstance(data['contacts'], list):
            sys.exit(f'--constraints "{path}": "contacts" must be a JSON list.')
        if 'interfaces' in data and not isinstance(data['interfaces'], list):
            sys.exit(f'--constraints "{path}": "interfaces" must be a JSON list.')
        return data

    sys.exit(f'--constraints "{path}": expected a JSON object or list.')


def load_interaction_constraints_file(path):
    """Load and validate an OFold trunk interaction_constraints JSON file (schema v1)."""
    try:
        with open(path, encoding='utf-8-sig') as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        sys.exit(f'Cannot read --interaction_constraints JSON "{path}": {exc}')

    if not isinstance(data, dict):
        sys.exit(f'--interaction_constraints "{path}": expected a JSON object.')
    if 'exclusions' in data:
        sys.exit(
            f'--interaction_constraints "{path}": "exclusions" is unsupported in OFold schema v1.'
        )
    unknown = sorted(set(data) - {'sites', 'contacts', 'schema_version'})
    if unknown:
        sys.exit(
            f'--interaction_constraints "{path}": unknown top-level key(s) {unknown} '
            '(allowed: "sites", "contacts", "schema_version").'
        )
    if 'schema_version' in data:
        sv = data['schema_version']
        if isinstance(sv, bool) or sv != 1:
            sys.exit(f'--interaction_constraints "{path}": unsupported schema_version {sv!r} (expected 1).')
    if 'sites' in data and not isinstance(data['sites'], list):
        sys.exit(f'--interaction_constraints "{path}": "sites" must be a JSON list.')
    if 'contacts' in data and not isinstance(data['contacts'], list):
        sys.exit(f'--interaction_constraints "{path}": "contacts" must be a JSON list.')
    return data


def parse_seeds(raw):
    """Validate and deduplicate comma/whitespace-separated nonnegative integer seeds."""
    tokens = [tok for tok in re.split(r'[,\s]+', raw.strip()) if tok]
    if not tokens:
        sys.exit('--seeds was provided but contained no integers.')
    seeds = []
    seen = set()
    for tok in tokens:
        try:
            val = int(tok)
        except ValueError:
            sys.exit(f'Invalid --seeds value "{tok}": expected nonnegative integer(s).')
        if val < 0:
            sys.exit(f'Invalid --seeds value {val}: OFold requires nonnegative integer seeds.')
        if val not in seen:
            seen.add(val)
            seeds.append(val)
    return seeds


def estimate_smiles_heavy_atoms(smiles):
    """Heuristically count non-hydrogen heavy atoms in a SMILES string (returns >= 1)."""
    count = 0
    for bracket, bare in _SMILES_ATOM_RE.findall(smiles):
        if bracket:
            body = bracket.lstrip('0123456789')
            m = re.match(r'^([A-Z][a-z]?|se|as|[bcnops])', body)
            if m and m.group(1) not in ('H', 'D', 'T'):
                count += 1
        elif bare:
            count += 1
    return max(1, count)


def estimate_entity_tokens(entity):
    """Estimate OFold token count for one native entity row (summed across all copies)."""
    copies = len(entity['id']) if isinstance(entity['id'], list) else 1
    if 'protein' in entity:
        return len(entity['protein']) * copies
    if 'dna' in entity:
        return len(entity['dna']) * copies
    if 'rna' in entity:
        return len(entity['rna']) * copies
    if 'smiles' in entity:
        return estimate_smiles_heavy_atoms(entity['smiles']) * copies
    if 'ccd' in entity:
        per_copy = _KNOWN_CCD_HEAVY_ATOMS.get(entity['ccd'].upper(), 1)
        return max(1, per_copy) * copies
    return copies


def count_job_chains(job):
    return sum(len(e['id']) if isinstance(e['id'], list) else 1 for e in job['entities'])


def estimate_job_tokens(job):
    return sum(estimate_entity_tokens(e) for e in job['entities'])


def protein_entity(id_gen, seq, copies=1):
    return {'id': alloc_ids(id_gen, copies), 'protein': seq}


def append_extras(entities, id_gen, extras):
    if extras['dna'] is not None:
        entities.append({'id': alloc_ids(id_gen, extras['dna_copies']), 'dna': extras['dna']})
    if extras['rna'] is not None:
        entities.append({'id': alloc_ids(id_gen, extras['rna_copies']), 'rna': extras['rna']})
    if extras['ligand'] is not None:
        lkind, lval = extras['ligand']
        entities.append({'id': alloc_ids(id_gen, extras['ligand_copies']), lkind: lval})
    if extras['ion'] is not None:
        entities.append({'id': alloc_ids(id_gen, extras['ion_copies']), 'ccd': extras['ion']})
    return entities


def make_record(name, entities, extras):
    """Build a strictly valid native OFold JSON record (only keys in _RECORD_KEYS)."""
    rec = {'name': name, 'entities': entities}
    if extras['constraints'] is not None:
        rec['constraints'] = copy.deepcopy(extras['constraints'])
    if extras['interaction_constraints'] is not None:
        rec['interaction_constraints'] = copy.deepcopy(extras['interaction_constraints'])
    return rec


def _read_pairs(path, A, B):
    try:
        with open(path, encoding='utf-8-sig') as f:
            lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith('#')]
    except OSError as exc:
        sys.exit(f'Cannot open pairs file "{path}": {exc}')
    if not lines:
        sys.exit(f'No rows found in {path}')
    sample = ''.join(lines[:50])
    if '\t' in sample:
        rows = [r for r in csv.reader(lines, delimiter='\t') if any(c.strip() for c in r)]
    elif ',' in sample:
        rows = [r for r in csv.reader(lines, delimiter=',') if any(c.strip() for c in r)]
    else:
        rows = [ln.split() for ln in lines]

    if rows and len(rows[0]) >= 2:
        c0, c1 = rows[0][0].strip(), rows[0][1].strip()
        if c0 not in A and c1 not in B:
            print(f'Skipping header row: {c0}, {c1}', file=sys.stderr)
            rows = rows[1:]

    out = []
    for idx, r in enumerate(rows, 1):
        if len(r) < 2:
            sys.exit(f'{path}: data row {idx} has fewer than 2 columns: {r!r}')
        ida, idb = r[0].strip(), r[1].strip()
        if ida not in A:
            sys.exit(f'pair id "{ida}" (row {idx}) not found in fasta_a')
        if idb not in B:
            sys.exit(f'pair id "{idb}" (row {idx}) not found in fasta_b')
        out.append((ida, idb))
    if not out:
        sys.exit(f'No valid pair rows found in {path}')
    return out


def prepare_extras(a):
    """Validate and resolve all job-level extras once before generating records."""
    return {
        'dna': clean_seq(a.dna, '--dna', kind='dna') if a.dna is not None else None,
        'dna_copies': a.dna_copies,
        'rna': clean_seq(a.rna, '--rna', kind='rna') if a.rna is not None else None,
        'rna_copies': a.rna_copies,
        'ligand': resolve_ligand(a.ligand, a.ligand_type) if a.ligand is not None else None,
        'ligand_copies': a.ligand_copies,
        'ion': resolve_ion(a.ion) if a.ion is not None else None,
        'ion_copies': a.ion_copies,
        'constraints': load_tfg_constraints(a.constraints) if a.constraints is not None else None,
        'interaction_constraints': (
            load_interaction_constraints_file(a.interaction_constraints)
            if a.interaction_constraints is not None
            else None
        ),
    }


def build_jobs(a, extras):
    jobs = []
    if a.mode == 'monomer':
        for nm, sq in read_fasta(a.fasta).items():
            id_gen = chain_letters()
            ents = append_extras([protein_entity(id_gen, sq, 1)], id_gen, extras)
            jobs.append(make_record(sanitize(nm), ents, extras))

    elif a.mode == 'homomer':
        for nm, sq in read_fasta(a.fasta).items():
            id_gen = chain_letters()
            ents = append_extras([protein_entity(id_gen, sq, a.copies)], id_gen, extras)
            jobs.append(make_record(sanitize(f'{nm}_x{a.copies}'), ents, extras))

    elif a.mode == 'all_pairs':
        A = read_fasta(a.fasta_a)
        if a.fasta_b:
            pairs = list(product(A.items(), read_fasta(a.fasta_b).items()))
        else:
            items = list(A.items())
            pairs = []
            for i in range(len(items)):
                lo = i if a.include_self else i + 1
                for j in range(lo, len(items)):
                    pairs.append((items[i], items[j]))
        for (na, sa), (nb, sb) in pairs:
            id_gen = chain_letters()
            ents = append_extras(
                [protein_entity(id_gen, sa, a.copies_a), protein_entity(id_gen, sb, a.copies_b)],
                id_gen,
                extras,
            )
            jobs.append(make_record(sanitize(f'{na}__{nb}'), ents, extras))

    elif a.mode == 'pairs':
        A = read_fasta(a.fasta_a)
        B = read_fasta(a.fasta_b) if a.fasta_b else A
        for ida, idb in _read_pairs(a.pairs, A, B):
            id_gen = chain_letters()
            ents = append_extras(
                [protein_entity(id_gen, A[ida], a.copies_a), protein_entity(id_gen, B[idb], a.copies_b)],
                id_gen,
                extras,
            )
            jobs.append(make_record(sanitize(f'{ida}__{idb}'), ents, extras))

    # Make job names strictly unique (tracks full used set to avoid base_2 collisions).
    used = set()
    for jb in jobs:
        base = jb['name']
        cand = base
        suffix = 2
        while cand in used:
            cand = f'{base}_{suffix}'
            suffix += 1
        jb['name'] = cand
        used.add(cand)

    if not jobs:
        sys.exit('No jobs generated - check your inputs.')
    return jobs


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('mode', choices=['monomer', 'homomer', 'all_pairs', 'pairs'])
    p.add_argument('--fasta', help='input protein FASTA (monomer, homomer)')
    p.add_argument('--fasta_a', help='first protein FASTA (all_pairs, pairs)')
    p.add_argument('--fasta_b', help='optional second protein FASTA (all_pairs, pairs)')
    p.add_argument('--pairs', help='TSV/CSV/whitespace file with columns idA,idB (pairs mode)')
    p.add_argument('--copies', type=int, default=2, help='homomer copy number (default: 2)')
    p.add_argument('--copies_a', type=int, default=1, help='copy number for fasta_a chains (default: 1)')
    p.add_argument('--copies_b', type=int, default=1, help='copy number for fasta_b chains (default: 1)')
    p.add_argument(
        '--include_self',
        action='store_true',
        help='all_pairs within one FASTA: also pair sequence i with itself',
    )
    p.add_argument(
        '--dna',
        help='optional DNA sequence attached to every job (validates A, C, G, T, I, N)',
    )
    p.add_argument('--dna_copies', type=int, default=1, help='copies of --dna chain (default: 1)')
    p.add_argument(
        '--rna',
        help='optional RNA sequence attached to every job (validates A, C, G, U, I, N)',
    )
    p.add_argument('--rna_copies', type=int, default=1, help='copies of --rna chain (default: 1)')
    p.add_argument(
        '--ligand',
        help='optional ligand attached to every job: CCD_XXX, bare 1-5 char CCD code, or SMILES',
    )
    p.add_argument(
        '--ligand_type',
        choices=['auto', 'ccd', 'smiles'],
        default='auto',
        help='how to interpret --ligand (default: auto)',
    )
    p.add_argument('--ligand_copies', type=int, default=1, help='copies of --ligand (default: 1)')
    p.add_argument('--ion', help='optional bare CCD ion code attached to every job, e.g. MG, ZN, NA')
    p.add_argument('--ion_copies', type=int, default=1, help='copies of --ion (default: 1)')
    p.add_argument(
        '--constraints',
        metavar='FILE',
        help='optional TFG constraints JSON file (inlined into every job record; works on all checkpoints)',
    )
    p.add_argument(
        '--interaction_constraints',
        metavar='FILE',
        help='optional trunk SITE/CONTACT interaction_constraints JSON file (inlined; requires high-constraint)',
    )
    p.add_argument(
        '--seeds',
        help=(
            'comma-separated nonnegative integer seeds recorded in <name>_manifest.csv and '
            'the printed `ofold pred -s` command (NOT embedded in JSON, as OFold rejects unknown record keys)'
        ),
    )
    p.add_argument('-o', '--out_dir', default='batch_inputs', help='output directory (default: batch_inputs)')
    p.add_argument('--name', default='batch', help='base name for output JSON file(s) (default: batch)')
    p.add_argument('--chunk', type=int, default=0, help='split into files of N jobs (0 = single file)')
    a = p.parse_args()

    # Minimal arg sanity per mode
    if a.mode in ('monomer', 'homomer') and not a.fasta:
        p.error(f'{a.mode} needs --fasta')
    if a.mode == 'all_pairs' and not a.fasta_a:
        p.error('all_pairs needs --fasta_a (and optionally --fasta_b)')
    if a.mode == 'pairs' and not (a.pairs and a.fasta_a):
        p.error('pairs needs --pairs and --fasta_a (and --fasta_b if cross-set)')
    for flag in ('copies', 'copies_a', 'copies_b', 'dna_copies', 'rna_copies', 'ligand_copies', 'ion_copies'):
        if getattr(a, flag) < 1:
            p.error(f'--{flag} must be >= 1')
    if a.chunk < 0:
        p.error('--chunk must be >= 0')
    if not a.name.strip() or '/' in a.name or '\\' in a.name or '..' in a.name:
        p.error('--name must be a clean filename stem without path separators or ".."')

    seeds = parse_seeds(a.seeds) if a.seeds is not None else None
    seeds_str = ','.join(str(s) for s in seeds) if seeds is not None else None

    extras = prepare_extras(a)
    jobs = build_jobs(a, extras)
    os.makedirs(a.out_dir, exist_ok=True)
    chunks = [jobs] if a.chunk <= 0 else [jobs[i:i + a.chunk] for i in range(0, len(jobs), a.chunk)]

    manifest_rows = []
    for ci, ch in enumerate(chunks):
        suffix = '' if len(chunks) == 1 else f'_{ci + 1:03d}'
        fp = os.path.join(a.out_dir, f'{a.name}{suffix}.json')
        with open(fp, 'w', encoding='utf-8') as f:
            json.dump(ch, f, indent=2)
            f.write('\n')
        for jb in ch:
            row = [
                os.path.basename(fp),
                jb['name'],
                len(jb['entities']),
                count_job_chains(jb),
                estimate_job_tokens(jb),
            ]
            if seeds_str is not None:
                row.append(seeds_str)
            manifest_rows.append(row)
        print(f'wrote {fp}  ({len(ch)} jobs)')

    manifest_path = os.path.join(a.out_dir, f'{a.name}_manifest.csv')
    header = ['json_file', 'job_name', 'n_entities', 'n_chains', 'est_tokens']
    if seeds_str is not None:
        header.append('seeds')
    with open(manifest_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(manifest_rows)

    model_hint = 'high-constraint' if extras['interaction_constraints'] is not None else 'high'
    seed_hint = f' -s {seeds_str}' if seeds_str is not None else ''
    out_display = a.out_dir.rstrip(os.sep) or a.out_dir
    sample_file = os.path.join(out_display, f'{a.name}{"" if len(chunks) == 1 else "_001"}.json')
    print(
        f'\nTotal {len(jobs)} jobs across {len(chunks)} file(s) in {out_display}/  '
        f'(+ {os.path.basename(manifest_path)}).'
    )
    print('Next: upload <file>.json to B1 in ofold_batch.ipynb, or run locally:')
    print(
        f'  ofold pred -i {sample_file} -m {model_hint} -o ./outputs{seed_hint} '
        '--no-template-search --save-pae --save-pde --save-contact-probs'
    )
    if extras['dna'] is not None or extras['rna'] is not None:
        print(
            'Note: jobs contain DNA/RNA chains. For local `ofold pred`, add --no-msa-search '
            '(or supply precomputed MSAs) unless local nucleic-acid databases are installed; '
            'ofold_batch.ipynb handles protein MSA search automatically.'
        )


if __name__ == '__main__':
    main()

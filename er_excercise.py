
import argparse, re
from urllib.parse import urlparse
import pandas as pd

# ---------- Optional deps (safe fallbacks if missing) ----------
try:
    import tldextract
except Exception:
    tldextract = None

try:
    import jellyfish
except Exception:
    jellyfish = None

try:
    from rapidfuzz.string_metric import levenshtein
except Exception:
    levenshtein = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    TfidfVectorizer = None
    cosine_similarity = None

try:
    from scipy.optimize import linear_sum_assignment
except Exception:
    linear_sum_assignment = None

# ---------- Header normalization ----------
_ALIAS_MAP = {
    'company name':'name','company':'name','name':'name',
    'phone number':'phone','phonenumber':'phone','phone':'phone',
    'website url':'website','web site':'website','site':'website','url':'website','website':'website',
    'street address':'address','addr':'address','address':'address',
}

def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for c in df.columns:
        key = str(c).strip().lower().replace('\u00a0',' ')
        key = re.sub(r'\s+', ' ', key).strip()
        if key in _ALIAS_MAP:
            rename[c] = _ALIAS_MAP[key]
    return df.rename(columns=rename).copy()

def _safe_series(df: pd.DataFrame, col: str, default: str = '') -> pd.Series:
    if col in df.columns:
        return df[col].fillna('').astype(str)
    return pd.Series([default]*len(df), index=df.index, dtype=str)

# ---------- Field normalization ----------
SUFFIXES = re.compile(r'\b(incorporated|inc|llc|l\.l\.c|corp|corporation|ltd|co|llp|pllc|plc)\b\.?', re.I)
PUNCT = re.compile(r'[^a-z0-9\s]')

def normalize_phone(s: str) -> str:
    digits = re.sub(r'\D','', s or '')
    if len(digits) >= 10:
        return digits[-10:]
    return digits[-7:] if len(digits) >= 7 else digits

def extract_sld(url: str) -> str:
    u = (url or '').strip().lower()
    if not u: return ''
    if not (u.startswith('http://') or u.startswith('https://')):
        u = 'http://' + u
    host = urlparse(u).hostname or ''
    host = host.lstrip('www.')
    if tldextract:
        ext = tldextract.extract(host)
        return ext.domain or (host.split('.')[0] if host else '')
    parts = host.split('.')
    return parts[-2] if len(parts) >= 2 else (parts[0] if parts else '')

def normalize_name(s: str) -> str:
    s = (s or '').lower()
    s = SUFFIXES.sub('', s)
    s = PUNCT.sub(' ', s)
    s = re.sub(r'\s+',' ', s).strip()
    return s

def name_phonetic(s: str) -> str:
    s = normalize_name(s)
    if not s: return ''
    if jellyfish:
        p,q = jellyfish.double_metaphone(s)
        return p or q or ''
    return re.sub(r'[aeiou\s]','', s)

ABBR = {'st':'street','rd':'road','ave':'avenue','av':'avenue','blvd':'boulevard','ln':'lane','dr':'drive','hwy':'highway','ct':'court','pl':'place'}
def normalize_address(addr: str) -> dict:
    s = (addr or '').lower()
    s = PUNCT.sub(' ', s)
    s = re.sub(r'\s+',' ', s).strip()
    s = ' '.join(ABBR.get(tok,tok) for tok in s.split())
    m = re.match(r'(?P<num>\d+)\s+(?P<street>.+)', s)
    return {'raw': s, 'num': m.group('num') if m else '', 'street': m.group('street') if m else s}

def add_normalized_columns(df: pd.DataFrame, side: str) -> pd.DataFrame:
    out = standardize_columns(df).copy()
    name_s  = _safe_series(out, 'name')
    phone_s = _safe_series(out, 'phone')
    web_s   = _safe_series(out, 'website')
    addr_s  = _safe_series(out, 'address')

    out[f'{side}_phone_norm'] = phone_s.apply(normalize_phone)
    out[f'{side}_sld']        = web_s.apply(extract_sld)
    out[f'{side}_name_norm']  = name_s.apply(normalize_name)
    out[f'{side}_name_phon']  = name_s.apply(name_phonetic)

    addr_dict = addr_s.apply(normalize_address)
    out[f'{side}_addr_dict']   = addr_dict
    out[f'{side}_addr_num']    = addr_dict.apply(lambda d: d['num'])
    out[f'{side}_addr_street'] = addr_dict.apply(lambda d: d['street'])
    return out

# ---------- Blocking (no city/state) ----------
def block_pairs(A: pd.DataFrame, B: pd.DataFrame) -> pd.DataFrame:
    pairs_phone = (
        A[['id','A_phone_norm']].rename(columns={'id':'id_A','A_phone_norm':'key'})
        .merge(B[['id','B_phone_norm']].rename(columns={'id':'id_B','B_phone_norm':'key'}), on='key')
        .assign(block='phone')
    )
    pairs_sld = (
        A[['id','A_sld']].rename(columns={'id':'id_A','A_sld':'key'})
        .merge(B[['id','B_sld']].rename(columns={'id':'id_B','B_sld':'key'}), on='key')
        .assign(block='sld')
    )
    A_k = A.assign(k=A['A_name_phon'])
    B_k = B.assign(k=B['B_name_phon'])
    pairs_name = (
        A_k[['id','k']].rename(columns={'id':'id_A','k':'key'})
        .merge(B_k[['id','k']].rename(columns={'id':'id_B','k':'key'}), on='key')
        .assign(block='namephon')
    )
    pairs = pd.concat([pairs_phone, pairs_sld, pairs_name], ignore_index=True)
    return pairs[['id_A','id_B','block']].drop_duplicates()

# ---------- Similarities ----------
def jaro_winkler_safe(a,b):
    a,b = a or '', b or ''
    if jellyfish:
        return jellyfish.jaro_winkler_similarity(a,b)
    sa,sb = set(a.split()), set(b.split())
    return len(sa & sb) / max(1, len(sa | sb))

def name_cosine(a,b, cache={}):
    a,b = a or '', b or ''
    if not a and not b: return 0.0
    if TfidfVectorizer is None:
        return jaro_winkler_safe(a,b)
    key=(a,b)
    if key in cache: return cache[key]
    vec = TfidfVectorizer(ngram_range=(2,3), min_df=1, analyzer='char')
    X = vec.fit_transform([a,b])
    from sklearn.metrics.pairwise import cosine_similarity
    sim = cosine_similarity(X[0], X[1]).item()
    cache[key]=sim
    return sim

def street_distance(a,b):
    a,b = a or '', b or ''
    if not a and not b: return 0
    if levenshtein: return levenshtein(a,b)
    return abs(len(a)-len(b))

def build_pair_feature_df(A,B,pairs):
    feats = pairs.merge(A, left_on='id_A', right_on='id', how='left')                  .merge(B, left_on='id_B', right_on='id', how='left', suffixes=('_Arow','_Brow'))
    rows=[]
    for _,r in feats.iterrows():
        f = {
            'id_A': r['id_A'], 'id_B': r['id_B'], 'block': r['block'],
            'phone_eq': int((r.get('A_phone_norm','') or '') == (r.get('B_phone_norm','') or '')),
            'domain_eq': int((r.get('A_sld','') or '') == (r.get('B_sld','') or '')),
            'name_cosine': name_cosine(r.get('A_name_norm',''), r.get('B_name_norm','')),
            'name_jw': jaro_winkler_safe(r.get('A_name_norm',''), r.get('B_name_norm','')),
            'name_phon_eq': int((r.get('A_name_phon','') or '') == (r.get('B_name_phon','') or '')),
            'housenum_eq': int((r.get('A_addr_num','') or '') == (r.get('B_addr_num','') or '')),
        }
        ed = street_distance(r.get('A_addr_street',''), r.get('B_addr_street',''))
        f['street_ed'] = ed
        f['street_close'] = int(ed <= 2 and ed > 0)
        rows.append(f)
    return pd.DataFrame(rows)

# ---------- Scoring & rules ----------
def score_pair(f):
    w = {'phone_eq':2.1,'domain_eq':1.6,'name_cosine':2.0,'name_jw':1.0,'name_phon_eq':0.5,'housenum_eq':0.6,'street_close':0.4}
    return (w['phone_eq']*f['phone_eq'] + w['domain_eq']*f['domain_eq'] +
            w['name_cosine']*f['name_cosine'] + w['name_jw']*f['name_jw'] +
            w['name_phon_eq']*f['name_phon_eq'] + w['housenum_eq']*f['housenum_eq'] +
            w['street_close']*f['street_close'])

def rule_decision(f):
    if f['phone_eq'] and (f['domain_eq'] or f['name_cosine'] >= 0.85):
        return 'match'
    if f['domain_eq'] and f['name_cosine'] >= 0.80:
        return 'match'
    if f['name_cosine'] >= 0.90 and (f['street_close'] or f['housenum_eq']):
        return 'match'
    return 'possible'

def score_and_decide(feat_df):
    out = feat_df.copy()
    out['score'] = out.apply(score_pair, axis=1)
    out['decision_rule'] = out.apply(rule_decision, axis=1)
    return out

# ---------- One-to-one ----------
def enforce_one_to_one(scored_df, method='hungarian'):
    cand = scored_df[scored_df['decision_rule'] == 'match'][['id_A','id_B','score']].copy()
    if cand.empty: return cand.assign(keep=False)
    cand = cand.sort_values('score', ascending=False).drop_duplicates(['id_A','id_B'], keep='first')
    if method=='hungarian' and linear_sum_assignment is not None:
        import numpy as np
        A_ids = cand['id_A'].astype(object).unique().tolist()
        B_ids = cand['id_B'].astype(object).unique().tolist()
        A_idx = {a:i for i,a in enumerate(A_ids)}
        B_idx = {b:i for i,b in enumerate(B_ids)}
        cost = np.full((len(A_ids), len(B_ids)), 1e6, dtype=float)
        for _,r in cand.iterrows():
            cost[A_idx[r['id_A']], B_idx[r['id_B']]] = -r['score']
        row_ind, col_ind = linear_sum_assignment(cost)
        keep_pairs = {(A_ids[i], B_ids[j]) for i,j in zip(row_ind, col_ind) if cost[i,j] < 1e5}
        cand['keep'] = cand.apply(lambda r: (r['id_A'], r['id_B']) in keep_pairs, axis=1)
        return cand
    usedA, usedB, keep = set(), set(), []
    for _,r in cand.sort_values('score', ascending=False).iterrows():
        if r['id_A'] in usedA or r['id_B'] in usedB: keep.append(False)
        else:
            usedA.add(r['id_A']); usedB.add(r['id_B']); keep.append(True)
    cand['keep']=keep
    return cand

# ---------- Orchestrator ----------
def resolve_entities(dfA, dfB):
    A, B = dfA.copy(), dfB.copy()
    if 'id' not in A.columns: A = A.reset_index(drop=False).rename(columns={'index':'id'})
    if 'id' not in B.columns: B = B.reset_index(drop=False).rename(columns={'index':'id'})
    A = add_normalized_columns(A, 'A')
    B = add_normalized_columns(B, 'B')
    pairs = block_pairs(A,B)
    if pairs.empty:
        return (pd.DataFrame(columns=['id_A','id_B','score']), pd.DataFrame(columns=['id_A','id_B','score']))
    feats = build_pair_feature_df(A,B,pairs)
    scored = score_and_decide(feats)
    resolved = enforce_one_to_one(scored, method='hungarian')
    final_matches = resolved[resolved['keep']].copy()
    possibles = scored[scored['decision_rule']=='possible'][['id_A','id_B','score']].copy()
    disp = ['id','name','phone','website','address']  # no city/state
    final_matches = final_matches.merge(A[disp].add_prefix('A_'), left_on='id_A', right_on='A_id', how='left')                                  .merge(B[disp].add_prefix('B_'), left_on='id_B', right_on='B_id', how='left')                                  .sort_values('score', ascending=False)
    possibles = possibles.merge(A[disp].add_prefix('A_'), left_on='id_A', right_on='A_id', how='left')                          .merge(B[disp].add_prefix('B_'), left_on='id_B', right_on='B_id', how='left')                          .sort_values('score', ascending=False)
    return final_matches, possibles

# ---------- Excel IO ----------
def read_excel_tables(xlsx_path: str, sheet_a: str|None, sheet_b: str|None):
    book = pd.read_excel(xlsx_path, sheet_name=None)
    if sheet_a and sheet_b:
        if sheet_a not in book or sheet_b not in book:
            raise ValueError(f"Sheets not found. Available: {list(book.keys())}")
        return book[sheet_a], book[sheet_b]
    non_empty = [(n,df) for n,df in book.items() if df is not None and not df.empty]
    if len(non_empty) < 2:
        raise ValueError("Need at least two non-empty sheets.")
    return non_empty[0][1], non_empty[1][1]

def write_results(matches: pd.DataFrame, possibles: pd.DataFrame, out_path: str):
    with pd.ExcelWriter(out_path, engine='xlsxwriter') as wr:
        matches.to_excel(wr, sheet_name='Matches', index=False)
        possibles.to_excel(wr, sheet_name='Possibles', index=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input','-i', required=True)
    ap.add_argument('--sheet-a')
    ap.add_argument('--sheet-b')
    ap.add_argument('--out','-o', default='entity_resolution_results.xlsx')
    args = ap.parse_args()
    dfA, dfB = read_excel_tables(args.input, args.sheet_a, args.sheet_b)
    matches, possibles = resolve_entities(dfA, dfB)
    write_results(matches, possibles, args.out)
    print(f'Done. Wrote: {args.out}')
    print(f'Matches rows: {len(matches)} | Possibles rows: {len(possibles)}')

if __name__ == '__main__':
    main()

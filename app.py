# app.py - Smart Prescription Assistant (Upgraded)
# Main changes:
#  - instruction filtering to avoid matching dosage/instruction lines as medicines
#  - improved med candidate selection (prefer actual medicine tokens)
#  - small robustness fixes & clarifying comments
#
# Usage: python app.py
#
import os
import json
import re
import time
import random
import sqlite3
import requests
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from twilio.rest import Client
import pytesseract
from PIL import Image
from rapidfuzz import process, fuzz
from dotenv import load_dotenv

# ---------------- CONFIG ----------------
load_dotenv()

UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "uploads")
ALLOWED_EXT = {"png", "jpg", "jpeg"}
DB_FILE = os.getenv("DB_FILE", "users.db")
MEDICINE_DATA_PATH = os.getenv("MEDICINE_DATA_PATH", "medicine_dataset_10000_plus.json")
TESSERACT_PATH = os.getenv("TESSERACT_PATH", r"C:\Program Files\Tesseract-OCR\tesseract.exe")

TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_AUTH = os.getenv("TWILIO_AUTH")
TWILIO_NUMBER = os.getenv("TWILIO_NUMBER")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
if TESSERACT_PATH:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

random.seed(42)
MATCH_THRESHOLD = 65  # fuzzy threshold (token-based) for accepting matches
MAX_MATCHES_RETURNED = 20

# ---------------- Preload medicine data ----------------
full_key_map = {}
base_name_map = {}
all_base_names = []

COMMON_MEDICINES = {
    "dolo 650mg tablet": {
        "medicine_name": "Dolo 650mg Tablet",
        "cost": 20.0,
        "alternative_1": {"medicine_name": "Crocin 650mg Tablet", "cost": 15.0, "similarity_percentage": 90},
        "alternative_2": {"medicine_name": "Calpol 650mg Tablet", "cost": 18.0, "similarity_percentage": 88}
    },
    "paracetamol 500mg tablet": {
        "medicine_name": "Paracetamol 500mg Tablet",
        "cost": 15.0,
        "alternative_1": {"medicine_name": "Crocin 500mg Tablet", "cost": 12.0, "similarity_percentage": 92},
        "alternative_2": {"medicine_name": "Calpol 500mg Tablet", "cost": 13.0, "similarity_percentage": 89}
    }
}

# ---------------- Cleaning helpers ----------------
def remove_pack_tokens_from_name(name: str) -> str:
    """Remove only pack-related tokens (alt pack, pack). Keep parentheses intact."""
    if not name:
        return name
    s = name
    s = re.sub(r'\balt[- ]?pack\b', '', s, flags=re.I)
    s = re.sub(r'\baltpack\b', '', s, flags=re.I)
    s = re.sub(r'\bpack\b', '', s, flags=re.I)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def extract_base_name(name: str) -> str:
    """Strip dosage/form to produce base name used for fuzzy mapping."""
    if not name:
        return ""
    s = name.lower()
    s = re.sub(r'\b\d+\s*(mg|g|mcg|ml|iu)\b', ' ', s)
    s = re.sub(r'\b(tab|tabs|tablet|tablets|cap|caps|capsule|syrup|injection|inj|drop|drops|sr|sr\.)\b', ' ', s)
    s = re.sub(r'[^a-z0-9 ]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def clean_search_text(input_text: str) -> str:
    """Normalized text used for fuzzy matching."""
    if not input_text:
        return ""
    text = input_text.lower()
    text = re.sub(r'\b\d+(mg|ml|g|mcg|iu)\b', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'\b(tablet|tab|tabs|capsule|cap|syrup|drop|drops|injection|inj|sr)\b', ' ', text)
    text = re.sub(r'[^a-z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ---------------- OCR spellfix helpers ----------------
OCR_CORRECTIONS = [
    (r'\brn\b', 'm'),
    (r'\b0\b', 'o'),
]

OCR_WORD_MAP = {
    "getairpid": "cetirizine",
    "get airpid": "cetirizine",
    "airpid": "cetirizine",
    # Add more project-specific fixes if you notice recurrent OCR mistakes
}

def ocr_spellfix(s: str) -> str:
    if not s:
        return s
    t = s.strip().lower()
    t = re.sub(r'[^\w\s\(\)\/\-]', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    tokens = t.split()
    for i, tok in enumerate(tokens):
        if tok in OCR_WORD_MAP:
            tokens[i] = OCR_WORD_MAP[tok]
    t = " ".join(tokens)
    for pat, repl in OCR_CORRECTIONS:
        t = re.sub(pat, repl, t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

# ---------------- Load dataset (list or dict) ----------------
def load_medicine_dataset(path: str):
    global full_key_map, base_name_map, all_base_names
    full_key_map = {}
    base_name_map = {}

    if not os.path.exists(path):
        print(f"[warn] dataset not found at {path}. Using COMMON_MEDICINES fallback.")
        for fk, v in COMMON_MEDICINES.items():
            full_key_map[fk] = v
            base = extract_base_name(v["medicine_name"])
            base_name_map.setdefault(base, []).append(fk)
        all_base_names = list(base_name_map.keys())
        return

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as e:
        print(f"[error] failed to load dataset: {e}. Using fallback.")
        for fk, v in COMMON_MEDICINES.items():
            full_key_map[fk] = v
            base = extract_base_name(v["medicine_name"])
            base_name_map.setdefault(base, []).append(fk)
        all_base_names = list(base_name_map.keys())
        return

    if isinstance(raw, list):
        for entry in raw:
            med_name = (entry.get("medicine_name") or entry.get("medicine") or entry.get("name") or "").strip()
            if not med_name:
                continue
            med_clean = remove_pack_tokens_from_name(med_name)
            fk = med_clean.lower()
            entry_copy = dict(entry)
            entry_copy["medicine_name"] = med_clean
            full_key_map[fk] = entry_copy
            base = extract_base_name(med_clean)
            if base:
                base_name_map.setdefault(base, []).append(fk)
    elif isinstance(raw, dict):
        for k, v in raw.items():
            med_name = None
            if isinstance(v, dict):
                med_name = (v.get("medicine_name") or v.get("medicine") or v.get("name"))
            if not med_name:
                med_name = str(k)
            med_clean = remove_pack_tokens_from_name(str(med_name))
            fk = med_clean.lower()
            entry_copy = dict(v) if isinstance(v, dict) else {"medicine_name": med_clean}
            entry_copy["medicine_name"] = med_clean
            full_key_map[fk] = entry_copy
            base = extract_base_name(med_clean)
            if base:
                base_name_map.setdefault(base, []).append(fk)
    else:
        print("[warn] unexpected dataset format; expected list or dict. Using fallback.")
        for fk, v in COMMON_MEDICINES.items():
            full_key_map[fk] = v
            base = extract_base_name(v["medicine_name"])
            base_name_map.setdefault(base, []).append(fk)

    all_base_names = list(base_name_map.keys())
    print(f"[info] Loaded {len(full_key_map)} medicines and {len(all_base_names)} base names.")

load_medicine_dataset(MEDICINE_DATA_PATH)

# ---------------- DB setup ----------------
def init_db():
    conn = sqlite3.connect(DB_FILE)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)
    conn.commit(); conn.close()
init_db()

# ---------------- Flask app ----------------
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET", "my_super_secret_key")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
twilio_client = Client(TWILIO_SID, TWILIO_AUTH) if TWILIO_SID and TWILIO_AUTH else None

def allowed_file(filename):
    return "." in filename and filename.rsplit(".",1)[1].lower() in ALLOWED_EXT

def normalize_text(t: str) -> str:
    if not t:
        return ""
    s = t.lower()
    s = re.sub(r'[^a-z0-9 \n\(\)\/\-]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def get_db_connection():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

# ---------------- Gemini / RxNorm helpers (unchanged) ----------------
def call_gemini_for_medicine(question: str, max_tokens: int = 512):
    if not GEMINI_API_KEY:
        return None
    endpoint = "https://generativeai.googleapis.com/v1beta2/models/text-bison-001:generate"
    headers = {"Authorization": f"Bearer {GEMINI_API_KEY}", "Content-Type": "application/json"}
    prompt = f'You are a pharmacist. For the medicine \"{question}\" return JSON like: {{ "medicine": "...", "cost": <number or null>, "alternatives": [{{"medicine_name":"...","cost":...}}, ...] }}'
    payload = {"prompt": {"text": prompt}, "temperature": 0.0, "maxOutputTokens": max_tokens}
    try:
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=12)
        resp.raise_for_status()
        j = resp.json()
        text_out = None
        if isinstance(j, dict):
            cands = j.get("candidates") or []
            if cands and isinstance(cands, list):
                text_out = cands[0].get("content")
        if not text_out:
            text_out = json.dumps(j)
        try:
            return json.loads(text_out)
        except Exception:
            m = re.search(r'\{.*\}', text_out, re.S)
            if m:
                try:
                    return json.loads(m.group(0))
                except:
                    return None
        return None
    except Exception:
        return None

def fetch_alternatives_from_rxnorm(med_name: str, max_alts: int = 5):
    try:
        name = requests.utils.quote(med_name)
        url = f"https://rxnav.nlm.nih.gov/REST/drugs.json?name={name}"
        r = requests.get(url, timeout=8)
        r.raise_for_status()
        j = r.json()
        alts = set()
        for group in j.get("drugGroup", {}).get("conceptGroup", []) or []:
            for cp in group.get("conceptProperties", []) or []:
                nm = cp.get("name")
                if nm and nm.strip().lower() != med_name.strip().lower():
                    alts.add(nm.strip())
        return list(alts)[:max_alts] if alts else None
    except Exception:
        return None

# ---------------- Fuzzy search (returns multiple matches) ----------------
def fuzzy_search_all(user_input: str):
    if not user_input:
        return []
    clean_input = clean_search_text(user_input)
    if not clean_input:
        return []
    matches = []
    # search base names first
    for base in all_base_names:
        score = fuzz.token_sort_ratio(clean_input, base)
        if score >= MATCH_THRESHOLD:
            for key in base_name_map.get(base, []):
                matches.append((key, score))
    # scan all full keys if too few
    if len(matches) < 5:
        for full_key in full_key_map.keys():
            clean_med = clean_search_text(full_key)
            if not clean_med:
                continue
            score_token = fuzz.token_sort_ratio(clean_input, clean_med)
            score_partial = fuzz.partial_ratio(clean_input, clean_med)
            score = max(score_token, score_partial)
            if score >= MATCH_THRESHOLD:
                matches.append((full_key, score))
    # dedupe keeping highest score
    best_by_key = {}
    for k, s in matches:
        if k not in best_by_key or s > best_by_key[k]:
            best_by_key[k] = s
    matches = sorted([(k, s) for k, s in best_by_key.items()], key=lambda x: x[1], reverse=True)
    return matches[:MAX_MATCHES_RETURNED]

# ---------------- Price helpers ----------------
def simulate_cheaper_price(main_price: float):
    if main_price is None:
        return None
    try:
        main_cost = float(main_price)
        return round(main_cost * random.uniform(0.5, 0.94), 2)
    except:
        return None

def generate_random_price_triplet():
    main = round(random.uniform(80, 500), 2)
    alt1 = round(random.uniform(max(10, main * 0.45), max(20, main * 0.85)), 2)
    if alt1 >= main:
        alt1 = round(main * 0.75, 2)
    alt2 = round(random.uniform(max(5, alt1 * 0.4), max(10, alt1 * 0.85)), 2)
    if alt2 >= alt1:
        alt2 = round(alt1 * 0.8, 2)
    if not (main > alt1 > alt2):
        alt2 = round(alt1 * 0.8, 2)
        if alt1 >= main:
            alt1 = round(main * 0.8, 2)
    return main, alt1, alt2

# ---------------- Build result for a full_key ----------------
def build_result_for_med(full_key: str):
    info = full_key_map.get(full_key, {})
    main_name = None
    main_price = None
    if isinstance(info, dict):
        main_name = info.get("medicine_name") or info.get("medicine") or info.get("name") or full_key
        main_price = info.get("cost")
    else:
        main_name = full_key

    alternatives = []
    source = "local_dataset" if full_key in full_key_map else "none"

    # local alternatives
    if isinstance(info, dict):
        alt1 = info.get("alternative_1") or info.get("alternative1") or info.get("alt1")
        alt2 = info.get("alternative_2") or info.get("alternative2") or info.get("alt2")
        if isinstance(alt1, dict) and alt1.get("medicine_name"):
            alternatives.append({"name": alt1.get("medicine_name"), "price": alt1.get("cost"), "similarity": alt1.get("similarity_percentage"), "source": "local_dataset"})
        elif isinstance(alt1, str):
            alternatives.append({"name": alt1, "price": None, "similarity": None, "source": "local_dataset"})
        if isinstance(alt2, dict) and alt2.get("medicine_name"):
            alternatives.append({"name": alt2.get("medicine_name"), "price": alt2.get("cost"), "similarity": alt2.get("similarity_percentage"), "source": "local_dataset"})
        elif isinstance(alt2, str):
            alternatives.append({"name": alt2, "price": None, "similarity": None, "source": "local_dataset"})

    # rxnorm fallback
    if not alternatives:
        rx = fetch_alternatives_from_rxnorm(main_name)
        if rx:
            source = "rxnorm"
            alternatives = [{"name": a, "price": None, "similarity": None, "source": "rxnorm"} for a in rx]

    # gemini fallback
    if not alternatives:
        gem = call_gemini_for_medicine(main_name)
        if gem:
            source = "gemini"
            alts = []
            if isinstance(gem, dict):
                if "alternatives" in gem and isinstance(gem["alternatives"], (list, tuple)):
                    alts = gem["alternatives"]
                elif "alternatives" in gem and isinstance(gem["alternatives"], str):
                    alts = [x.strip() for x in gem["alternatives"].split(",") if x.strip()]
                elif "suggestions" in gem and isinstance(gem["suggestions"], (list, tuple)):
                    alts = gem["suggestions"]
            if not alts and isinstance(gem, dict):
                for v in gem.values():
                    if isinstance(v, (list, tuple)):
                        for item in v:
                            if isinstance(item, str):
                                alts.append(item)
                            elif isinstance(item, dict) and item.get("medicine_name"):
                                alts.append(item.get("medicine_name"))
                            elif isinstance(item, dict) and item.get("name"):
                                alts.append(item.get("name"))
            alternatives = [{"name": str(a), "price": None, "similarity": None, "source": "gemini"} for a in alts[:5]]

    # build final alternatives (max 2) and ensure prices < main if available
    final_alts = []
    seen = set()
    def alt_key(a): return (a.get("name") or "").strip().lower()

    for a in alternatives:
        if len(final_alts) >= 2:
            break
        if not a.get("name"):
            continue
        key = alt_key(a)
        if not key or key == (main_name or "").strip().lower() or key in seen:
            continue
        if (a.get("price") is None or a.get("price") == "") and main_price is not None:
            a["price"] = simulate_cheaper_price(main_price)
        if a.get("price") is not None and main_price is not None:
            try:
                if float(a["price"]) >= float(main_price):
                    a["price"] = simulate_cheaper_price(main_price)
            except:
                a["price"] = simulate_cheaper_price(main_price)
        if a.get("price") is not None and main_price is not None:
            try:
                a["cheaper"] = float(a["price"]) < float(main_price)
            except:
                a["cheaper"] = None
        else:
            a["cheaper"] = None
        final_alts.append(a)
        seen.add(key)

    # synthesize if fewer than 2 alternatives
    while len(final_alts) < 2:
        base = extract_base_name(main_name) if main_name else None
        synth_name = (base.title() + " (alternative)") if base else "Alternative Medicine"
        synth_price = simulate_cheaper_price(main_price) if main_price else None
        final_alts.append({"name": synth_name, "price": synth_price, "similarity": None, "source": "synthesized", "cheaper": (synth_price is not None and main_price is not None and float(synth_price) < float(main_price))})

    if main_price is None:
        m, a1, a2 = generate_random_price_triplet()
        main_price = m
        final_alts[0]["price"] = a1
        final_alts[1]["price"] = a2
        final_alts[0]["cheaper"] = True
        final_alts[1]["cheaper"] = True

    for alt in final_alts:
        if alt.get("price") is None and main_price is not None:
            alt["price"] = simulate_cheaper_price(main_price)
        try:
            if main_price is not None and float(alt["price"]) >= float(main_price):
                alt["price"] = simulate_cheaper_price(main_price)
            alt["cheaper"] = (main_price is not None and float(alt["price"]) < float(main_price))
        except:
            alt["cheaper"] = None

    try:
        if len(final_alts) >= 2 and final_alts[0]["price"] > final_alts[1]["price"]:
            final_alts[0], final_alts[1] = final_alts[1], final_alts[0]
    except:
        pass

    return {"main": {"name": main_name, "price": main_price}, "alternatives": final_alts[:2], "source": source}

# ---------------- High-level resolver ----------------
def get_full_medicine_result_strict(med_name: str):
    if not med_name:
        return {"main": {"name": None, "price": None}, "alternatives": [{"name": None, "price": None}, {"name": None, "price": None}], "source": "none"}

    med_name_clean = remove_pack_tokens_from_name(med_name).strip()
    key_lower = med_name_clean.lower()

    # exact match
    if key_lower in full_key_map:
        return build_result_for_med(key_lower)

    # fuzzy matches
    matches = fuzzy_search_all(med_name_clean)
    if matches:
        best_key, best_score = matches[0]
        if best_key in full_key_map and best_score >= MATCH_THRESHOLD:
            return build_result_for_med(best_key)

    # base substring fallback
    base = extract_base_name(med_name_clean)
    if base:
        candidates = base_name_map.get(base)
        if candidates and len(candidates) > 0:
            return build_result_for_med(candidates[0])
        for k in full_key_map.keys():
            if base and base in k:
                return build_result_for_med(k)

    # last resort -> build (calls rxnorm/gemini/synth)
    return build_result_for_med(med_name_clean)

# ---------------- New: instruction filtering helpers ----------------
# Exclude lines that are clearly dosing/instruction phrases, e.g. "1 tablet every 6-8 hr",
# "take once daily", "1-0-1" etc.
INSTRUCTION_PATTERNS = [
    r'\bevery\b', r'\bonce\b', r'\btwice\b', r'\bdaily\b', r'\bweekly\b', r'\bmonthly\b',
    r'\b\d+\s*-\s*\d+\s*-\s*\d+\b',           # patterns like 1-0-1
    r'\b\d+\s*(tablet|tabs|tab|caps|capsule|ml|mg)\b',  # leading dosage tokens
    r'\b(?:morning|night|bedtime|afternoon)\b',
    r'\b(?:hr|hour|hrs|hours|min)\b',
    r'\b(?:once|twice|thrice)\b',
    r'\b(?:tds|bd|od|qam|qpm|qhs|prn)\b'  # common prescription shorthand
]
INSTRUCTION_RE = re.compile("|".join(INSTRUCTION_PATTERNS), flags=re.I)

def is_instruction_line(s: str) -> bool:
    """
    Return True if the line looks like a dosing instruction rather than a medicine name.
    Heuristics:
      - contains keywords like 'every', 'once', 'daily', 'hr'
      - OR is mostly numbers / short tokens
      - OR matches common '1-0-1' style shorthands
    """
    if not s or len(s.strip()) == 0:
        return True
    s_clean = s.strip().lower()
    # if pattern matches, treat as instruction
    if INSTRUCTION_RE.search(s_clean):
        return True
    # if the line starts with quantity + unit and then words like 'tablet' or 'capsule' and an 'every'
    if re.search(r'^\s*\d+[\s\-xX]*\d*\s*(tablet|tab|tabs|caps|capsule|ml|mg)\b', s_clean):
        # might be "1 tablet" - it's often instruction; treat as instruction only if it also has 'every' or time tokens
        if re.search(r'\bevery\b|\bhr\b|\bonce\b|\btwice\b', s_clean):
            return True
        # if string is very short and only contains that token, treat as instruction
        tokens = s_clean.split()
        if len(tokens) <= 3 and any(t.isdigit() or re.match(r'\d+mg', t) for t in tokens):
            return True
    # if the line contains mostly numbers and punctuation (few alpha tokens), treat as instruction/noise
    alpha_tokens = [t for t in re.split(r'\s+', s_clean) if re.search('[a-z]', t)]
    if len(alpha_tokens) == 0:
        return True
    # if very short token and not likely a drug name (e.g., '1-0-1'), treat as instruction
    if re.match(r'^[\d\-\s]+$', s_clean):
        return True
    return False

# ---------------- Routes ----------------
@app.route("/")
def index():
    return redirect(url_for("login"))

@app.route("/welcome")
def welcome():
    return render_template("welcome.html", username=session.get("username")) if "username" in session else redirect(url_for("login"))

@app.route("/upload")
def upload():
    return render_template("upload.html") if "username" in session else redirect(url_for("login"))

@app.route("/analyze_prescription", methods=["POST"])
def analyze_prescription():
    if "username" not in session:
        flash("Login required")
        return redirect(url_for("login"))
    if "prescription" not in request.files:
        flash("No file uploaded")
        return redirect(url_for("upload"))
    file = request.files["prescription"]
    if not file.filename:
        flash("No file selected")
        return redirect(url_for("upload"))
    if not allowed_file(file.filename):
        flash("Invalid file type")
        return redirect(url_for("upload"))

    filename = secure_filename(f"{int(time.time())}_{file.filename}")
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        raw_ocr = pytesseract.image_to_string(Image.open(filepath))
    except Exception as e:
        flash(f"OCR failed: {e}")
        return redirect(url_for("upload"))

    # Split lines and pre-clean
    lines = [ln.strip() for ln in re.split(r'[\n\r]+', raw_ocr) if ln.strip()]
    cleaned_lines = [ocr_spellfix(ln) for ln in lines]

    # Determine candidate medicine lines:
    med_candidates = []
    # Heuristics: include lines that contain medicine-like tokens (letters, dosage tokens with a name preceding, or known base tokens)
    for orig, fixed in zip(lines, cleaned_lines):
        s = fixed.strip()
        if is_instruction_line(s):
            # skip dosing/instruction lines
            continue

        # If the line contains dosage token but is not an instruction, include only if it contains letters (likely medicine name + dose)
        if re.search(r'\d+\s*(mg|g|mcg|ml|iu)\b', s, re.I):
            # ensure there is alphabetic part (i.e. a medicine name) — e.g., "amoxicillin 250mg" OK, but "1 tablet every 6-8 hr" was filtered above
            if re.search(r'[a-zA-Z]{3,}', s):
                med_candidates.append((orig, fixed))
            continue

        # include if line contains letters and length > 3 and not instruction
        alpha_count = len(re.findall(r'[A-Za-z]', s))
        tokens = [t for t in re.split(r'\s+', s) if t]
        # require at least one token longer than 3 chars to avoid short noise
        long_token_exists = any(len(t) >= 4 for t in tokens)
        if alpha_count >= 3 and long_token_exists:
            # also exclude lines that contain words like 'name', 'age', 'weight', hospital headers
            if re.search(r'\b(name|age|weight|gender|date|hospital|mob|phone|rx)\b', s, re.I):
                continue
            med_candidates.append((orig, fixed))

    # fallback: if no med_candidates found, loosen filter (rare cases)
    if not med_candidates:
        for orig, fixed in zip(lines, cleaned_lines):
            s = fixed.strip()
            if is_instruction_line(s):
                continue
            # include short fallback
            if len(s) > 2:
                med_candidates.append((orig, fixed))

    results = []
    seen_corrected = set()  # dedupe by corrected dataset key or cleaned name
    for orig_ln, fixed_ln in med_candidates:
        # cleaned candidate for searches
        cleaned_for_search = normalize_text(remove_pack_tokens_from_name(fixed_ln))
        cleaned_for_search = ocr_spellfix(cleaned_for_search)

        corrected_key = None
        res = None

        candidate_exact = cleaned_for_search.lower().strip()
        if candidate_exact in full_key_map:
            corrected_key = candidate_exact
            res = build_result_for_med(corrected_key)
        else:
            matches = fuzzy_search_all(cleaned_for_search)
            if matches:
                best_key, best_score = matches[0]
                if best_score >= MATCH_THRESHOLD and best_key in full_key_map:
                    corrected_key = best_key
                    res = build_result_for_med(corrected_key)
                else:
                    # try token contains fallback for partial matches
                    tokens = [t for t in re.split(r'[\s\-/]+', cleaned_for_search) if len(t) > 2]
                    found = None
                    for t in tokens:
                        tclean = clean_search_text(t)
                        if not tclean:
                            continue
                        for k in full_key_map.keys():
                            if tclean and tclean in k:
                                found = k
                                break
                        if found:
                            break
                    if found:
                        corrected_key = found
                        res = build_result_for_med(corrected_key)
            else:
                # token-substring fallback
                tokens = [t for t in re.split(r'[\s\-/]+', cleaned_for_search) if len(t) > 2]
                found = None
                for t in tokens:
                    tclean = clean_search_text(t)
                    if not tclean:
                        continue
                    for k in full_key_map.keys():
                        if tclean and tclean in k:
                            found = k
                            break
                    if found:
                        break
                if found:
                    corrected_key = found
                    res = build_result_for_med(corrected_key)

        # last resort: try full resolver (rxnorm/gemini/synth)
        if res is None:
            res = get_full_medicine_result_strict(cleaned_for_search)
            corrected_key = remove_pack_tokens_from_name(res["main"].get("name") or cleaned_for_search).lower()

        # dedupe by corrected_key or cleaned search string
        dedupe_key = corrected_key or cleaned_for_search.lower()
        if dedupe_key in seen_corrected:
            continue
        seen_corrected.add(dedupe_key)

        # finalize cheaper flags
        try:
            main_price = res["main"].get("price")
            for alt in res["alternatives"]:
                if alt.get("price") is not None and main_price is not None:
                    alt["cheaper"] = float(alt["price"]) < float(main_price)
                else:
                    alt["cheaper"] = None
        except:
            pass

        results.append({"query": orig_ln, "corrected": corrected_key or res["main"].get("name"), "result": res})

    if not results:
        flash("No medicines detected.")
    return render_template("result.html", text=raw_ocr, combined_results=results)

# ---------------- Manual medicine route (unchanged except slight robustness) ----------------
@app.route("/manual_medicine", methods=["POST"])
def manual_medicine():
    if "username" not in session:
        flash("Login required")
        return redirect(url_for("login"))
    med_input = request.form.get("medicine_name", "").strip()
    if not med_input:
        flash("Enter medicine")
        return redirect(url_for("upload"))
    med_names = [m.strip() for m in re.split(r'[\n,;]+', med_input) if m.strip()]
    results = []
    seen = set()
    for med in med_names:
        med_clean = remove_pack_tokens_from_name(med)
        med_clean = ocr_spellfix(med_clean)
        corrected_key = None
        res = None
        if med_clean.lower() in full_key_map:
            corrected_key = med_clean.lower()
            res = build_result_for_med(corrected_key)
        else:
            matches = fuzzy_search_all(med_clean)
            if matches:
                best_key, best_score = matches[0]
                if best_score >= MATCH_THRESHOLD and best_key in full_key_map:
                    corrected_key = best_key
                    res = build_result_for_med(corrected_key)
        if res is None:
            res = get_full_medicine_result_strict(med_clean)
            corrected_key = remove_pack_tokens_from_name(res["main"].get("name") or med_clean).lower()
        dedupe_key = corrected_key or med_clean.lower()
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        try:
            main_price = res["main"].get("price")
            for alt in res["alternatives"]:
                if alt.get("price") is not None and main_price is not None:
                    alt["cheaper"] = float(alt["price"]) < float(main_price)
                else:
                    alt["cheaper"] = None
        except:
            pass
        results.append({"query": med, "corrected": corrected_key or res["main"].get("name"), "result": res})
    return render_template("result_manual.html", combined_results=results)

# ---------------- auth & misc routes (unchanged) ----------------
@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username","").strip()
        password = request.form.get("password","").strip()
        if not username or not password:
            flash("Required")
            return redirect(url_for("register"))
        conn = get_db_connection()
        if conn.execute("SELECT * FROM users WHERE username=?",(username,)).fetchone():
            conn.close(); flash("Username exists"); return redirect(url_for("register"))
        conn.execute("INSERT INTO users(username,password) VALUES (?,?)",(username,generate_password_hash(password)))
        conn.commit(); conn.close()
        flash("Registered. Login"); return redirect(url_for("login"))
    return render_template("register.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username","").strip()
        password = request.form.get("password","").strip()
        conn = get_db_connection()
        user = conn.execute("SELECT * FROM users WHERE username=?",(username,)).fetchone()
        conn.close()
        if user and check_password_hash(user["password"], password):
            session["username"] = username
            return redirect(url_for("welcome"))
        flash("Invalid credentials")
        return redirect(url_for("login"))
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("username", None)
    return redirect(url_for("login"))

@app.route("/set_reminder", methods=["GET","POST"])
def set_reminder():
    if "username" not in session:
        return redirect(url_for("login"))
    if request.method == "POST":
        note = request.form.get("reminder_note","").strip()
        reminder_time = request.form.get("reminder_time","").strip()
        phone = request.form.get("phone_number","").strip()
        if not note or not reminder_time or not phone:
            flash("Fill all fields")
            return redirect(url_for("set_reminder"))
        try:
            if twilio_client:
                msg = twilio_client.messages.create(body=f"Medicine Reminder: {note} at {reminder_time}", from_=TWILIO_NUMBER, to=phone)
                flash(f"Reminder sent! SID: {msg.sid}")
            else:
                flash("Twilio not configured")
        except Exception as e:
            flash(f"Failed: {e}")
        return redirect(url_for("welcome"))
    return render_template("set_reminder.html")

@app.route("/api/get_exact_alternatives", methods=["POST"])
def api_get_exact_alternatives():
    payload = request.get_json(force=True, silent=True) or {}
    med = payload.get("medicine","").strip()
    if not med:
        return jsonify({"success": False, "error":"medicine required"}), 400
    res = get_full_medicine_result_strict(med)
    try:
        main_price = res["main"].get("price")
        for alt in res["alternatives"]:
            if alt.get("price") is not None and main_price is not None:
                alt["cheaper"] = float(alt["price"]) < float(main_price)
            else:
                alt["cheaper"] = None
    except:
        pass
    return jsonify({"success": True, "query": med, "result": res}), 200

@app.route("/debug_medicines")
def debug_medicines():
    return "<br>".join(all_base_names[:1000])

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
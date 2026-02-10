# generate_10000_medicines.py
"""
Generate a JSON dataset of 10,000 medicines with realistic-ish Indian costs
and two cheaper alternatives per medicine.

Output: medicine_dataset_10000.json

Structure per item:
{
  "medicine_name": "<Name Strength Form>",
  "cost": <float>,
  "category": "<Category>",
  "alternative_1": {"medicine_name": "...", "cost": <float>, "similarity_percentage": <int>},
  "alternative_2": {"medicine_name": "...", "cost": <float>, "similarity_percentage": <int>}
}
"""

import json
import random
from tqdm import tqdm

# ---------------- CONFIG ----------------
NUM_RECORDS = 10000
OUTPUT_FILE = "medicine_dataset_10000.json"
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# ---------------- CATALOG (salts per category) ----------------
CATEGORIES = {
    "Analgesic / Antipyretic": [
        "Paracetamol", "Ibuprofen", "Diclofenac", "Aceclofenac", "Naproxen", "Tramadol", "Celecoxib"
    ],
    "Antibiotic": [
        "Amoxicillin", "Azithromycin", "Ciprofloxacin", "Levofloxacin", "Doxycycline", "Cefixime", "Cefuroxime"
    ],
    "Antihypertensive / Cardiac": [
        "Amlodipine", "Telmisartan", "Losartan", "Metoprolol", "Enalapril", "Atorvastatin"
    ],
    "Antidiabetic": [
        "Metformin", "Glimepiride", "Sitagliptin", "Saxagliptin", "Voglibose"
    ],
    "Antiallergic / Respiratory": [
        "Cetirizine", "Fexofenadine", "Montelukast", "Salbutamol", "Budesonide"
    ],
    "Gastrointestinal": [
        "Pantoprazole", "Omeprazole", "Domperidone", "Rabeprazole"
    ],
    "Vitamins / Supplements": [
        "Vitamin C", "Zinc", "Calcium", "Iron (Ferrous)", "Vitamin D3", "Multivitamin"
    ],
    "Dermatology / Topical": [
        "Clotrimazole", "Mupirocin", "Hydrocortisone", "Ketoconazole"
    ],
    "Pain / Anti-inflammatory (strong)": [
        "Morphine", "Buprenorphine", "Pregabalin"
    ],
    "Ophthalmic / ENT": [
        "Ofloxacin", "Moxifloxacin", "Tobramycin"
    ]
}

# strengths/forms pools (common)
STRENGTHS = ["50mg", "100mg", "125mg", "200mg", "250mg", "300mg", "400mg", "500mg", "650mg", "5ml", "10ml", "2%"]
FORMS = ["Tablet", "Capsule", "Syrup", "Injection", "Drop", "Ointment", "Cream"]

# base price ranges by category (₹)
PRICE_RANGES = {
    "Analgesic / Antipyretic": (15, 250),
    "Antibiotic": (40, 700),
    "Antihypertensive / Cardiac": (30, 900),
    "Antidiabetic": (40, 900),
    "Antiallergic / Respiratory": (30, 450),
    "Gastrointestinal": (20, 400),
    "Vitamins / Supplements": (20, 500),
    "Dermatology / Topical": (40, 600),
    "Pain / Anti-inflammatory (strong)": (150, 2000),
    "Ophthalmic / ENT": (60, 700)
}

# small list of adjectives to create variants (keeps uniqueness)
VARIANTS = ["", "SR", "CR", "XL", "XR", "Fast", "Plus", "Max", "Care"]

# ---------------- HELPERS ----------------
def make_medicine_name(salt: str, strength: str, form: str, variant: str = "") -> str:
    # Example: "Paracetamol 500mg Tablet" or "Paracetamol 500mg Tablet SR"
    parts = [salt.strip()]
    if strength:
        parts.append(strength)
    if form:
        parts.append(form)
    if variant:
        parts.append(variant)
    # filter empty parts and join
    return " ".join([p for p in parts if p]).strip()

def generate_price_for_category(category: str) -> float:
    lo, hi = PRICE_RANGES.get(category, (30, 500))
    # price per pack/strip approximate
    price = round(random.uniform(lo, hi), 2)
    return price

def pick_alternatives(main_salt: str, category: str, used_names: set):
    """
    Choose two alternatives from same category if possible, otherwise from other salts.
    Alternatives will be cheaper than main_price; cost will be simulated.
    Return list of two dicts: {medicine_name, cost, similarity_percentage}
    """
    salts = CATEGORIES.get(category, [])
    choices = [s for s in salts if s != main_salt]
    # if not enough choices, gather from other categories
    if len(choices) < 2:
        for cat, group in CATEGORIES.items():
            if cat == category: continue
            for s in group:
                if s not in choices and s != main_salt:
                    choices.append(s)
            if len(choices) >= 5:
                break

    # pick two different salts
    if not choices:
        choices = [main_salt]  # fallback

    alt_salts = random.sample(choices, k=min(2, len(choices)))

    return alt_salts

def calc_similarity(main_salt: str, alt_salt: str) -> int:
    """
    Simulated similarity percentage:
     - same base words -> higher similarity
     - related category -> moderate
     - different -> lower
    """
    ms = main_salt.lower()
    asalt = alt_salt.lower()
    if ms == asalt:
        return random.randint(92, 98)
    # share root word
    if any(token in asalt for token in ms.split()):
        return random.randint(82, 92)
    # otherwise moderate
    return random.randint(70, 86)

# ---------------- MAIN GENERATION ----------------
def generate_dataset(n_records: int = NUM_RECORDS):
    dataset = []
    used_names = set()

    # Build a large pool of candidate (salt, strength, form, variant) combinations to reach n_records uniquely
    pool = []
    for category, salts in CATEGORIES.items():
        for salt in salts:
            for strength in STRENGTHS:
                for form in FORMS:
                    for variant in VARIANTS:
                        name = make_medicine_name(salt, strength, form, variant)
                        pool.append((category, salt, strength, form, variant, name))
    # Shuffle pool
    random.shuffle(pool)

    # If pool smaller than required (unlikely), we will generate synthetic numeric suffixes
    idx = 0
    pidx = 0
    psize = len(pool)
    pbar = tqdm(total=n_records, desc="Generating dataset")
    while len(dataset) < n_records:
        if pidx < psize:
            category, salt, strength, form, variant, base_name = pool[pidx]
            pidx += 1
            # Ensure unique name: if collision, append small numeric suffix
            med_name = base_name
            if med_name.lower() in used_names:
                # append suffix to make unique
                med_name = f"{base_name} {idx+1}"
            used_names.add(med_name.lower())
        else:
            # fallback synthetic generation if pool exhausted
            # create synthetic salt-like name
            category = random.choice(list(CATEGORIES.keys()))
            salt_list = CATEGORIES[category]
            salt = random.choice(salt_list)
            strength = random.choice(STRENGTHS)
            form = random.choice(FORMS)
            variant = random.choice(VARIANTS)
            med_name = make_medicine_name(salt, strength, form, variant) + f" {idx+1}"
            used_names.add(med_name.lower())

        idx += 1

        # main price
        main_price = generate_price_for_category(category)

        # select alternatives salts
        alt_salts = pick_alternatives(salt, category, used_names)
        alts = []
        # Choose alt strengths/forms (can be different)
        for alt_salt in alt_salts[:2]:
            alt_strength = random.choice(STRENGTHS)
            alt_form = random.choice(FORMS)
            alt_variant = random.choice(VARIANTS)
            alt_name = make_medicine_name(alt_salt, alt_strength, alt_form, alt_variant)
            # ensure alt name not equal to main and unique-ish
            if alt_name.lower() == med_name.lower():
                alt_name = alt_name + " (Alt)"
            # alt cost must be cheaper than main price
            # generate alt cost in range [main_price*0.4, main_price*0.95]
            alt_cost = round(random.uniform(max(5.0, main_price * 0.4), max(6.0, main_price * 0.95)), 2)
            similarity = calc_similarity(salt, alt_salt)
            alts.append({
                "medicine_name": alt_name,
                "cost": alt_cost,
                "similarity_percentage": similarity
            })

        # Ensure alternatives are sorted (alt1 cheaper than alt2 or not required but keep order)
        if len(alts) >= 2:
            if alts[0]["cost"] > alts[1]["cost"]:
                alts[0], alts[1] = alts[1], alts[0]

        record = {
            "medicine_name": med_name,
            "cost": round(main_price, 2),
            "category": category,
            "alternative_1": alts[0] if len(alts) > 0 else {"medicine_name": None, "cost": None, "similarity_percentage": None},
            "alternative_2": alts[1] if len(alts) > 1 else {"medicine_name": None, "cost": None, "similarity_percentage": None}
        }

        dataset.append(record)
        pbar.update(1)

    pbar.close()
    return dataset

# ---------------- SAVE ----------------
if __name__ == "__main__":
    ds = generate_dataset(NUM_RECORDS)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out_f:
        json.dump(ds, out_f, indent=2, ensure_ascii=False)
    print(f"Saved {len(ds)} records to {OUTPUT_FILE}")
"""Generates the 150-pair ground-truth narrative consistency benchmark dataset."""

import json
import random
from pathlib import Path

SEED_TEMPLATES = [
    # 1. Eye Color & Facial Traits
    (
        "Ser Garrick Dayne",
        "physical_trait",
        "Ser Garrick Dayne has striking violet eyes inherited from his mother.",
        "Ser Garrick Dayne narrowed his dark brown eyes at the map.",
        "contradiction",
    ),
    (
        "Ser Garrick Dayne",
        "physical_trait",
        "Ser Garrick Dayne has striking violet eyes inherited from his mother.",
        "The firelight reflected off Ser Garrick's pale violet irises.",
        "entailment",
    ),
    (
        "Ser Garrick Dayne",
        "physical_trait",
        "Ser Garrick Dayne has striking violet eyes inherited from his mother.",
        "Ser Garrick Dayne fastened his wool cloak against the northern wind.",
        "neutral",
    ),
    # 2. Severed Limbs & Combat Injuries
    (
        "Lord Belmont",
        "physical_trait",
        "Lord Belmont's right hand was severed at the Battle of Redwater.",
        "Lord Belmont gripped his greatsword tightly with both hands.",
        "contradiction",
    ),
    (
        "Lord Belmont",
        "physical_trait",
        "Lord Belmont's right hand was severed at the Battle of Redwater.",
        "Lord Belmont raised his remaining left hand to signal the archers.",
        "entailment",
    ),
    (
        "Lord Belmont",
        "physical_trait",
        "Lord Belmont's right hand was severed at the Battle of Redwater.",
        "Lord Belmont ordered the vanguard to hold the river crossing.",
        "neutral",
    ),
    # 3. Destroyed Weapons & Inventory
    (
        "Lady Lyria",
        "inventory_item",
        "Lady Lyria's silver dagger was melted down in the siege of Oakhaven.",
        "Lady Lyria drew her silver dagger from her belt and cut the rope.",
        "contradiction",
    ),
    (
        "Lady Lyria",
        "inventory_item",
        "Lady Lyria's silver dagger was melted down in the siege of Oakhaven.",
        "Lady Lyria reached for her empty scabbard, remembering the melted blade.",
        "entailment",
    ),
    (
        "Lady Lyria",
        "inventory_item",
        "Lady Lyria's silver dagger was melted down in the siege of Oakhaven.",
        "Lady Lyria studied the treaty signed by the council.",
        "neutral",
    ),
    # 4. Castle Geography & Terrain
    (
        "Citadel of Snowpoint",
        "location",
        "The Citadel of Snowpoint stands atop the frozen peaks of the Frostfang Mountains.",
        "Waves crashed directly against the base of the Citadel of Snowpoint.",
        "contradiction",
    ),
    (
        "Citadel of Snowpoint",
        "location",
        "The Citadel of Snowpoint stands atop the frozen peaks of the Frostfang Mountains.",
        "Snowstorms battered the high stone towers of the Citadel of Snowpoint.",
        "entailment",
    ),
    (
        "Citadel of Snowpoint",
        "location",
        "The Citadel of Snowpoint stands atop the frozen peaks of the Frostfang Mountains.",
        "Three hundred knights garrisoned the Citadel of Snowpoint.",
        "neutral",
    ),
    # 5. Character Death & Mortality
    (
        "Master Orin",
        "allegiance",
        "Master Orin died of fever during the winter famine.",
        "Master Orin arrived at the council chamber to advise the young king.",
        "contradiction",
    ),
    (
        "Master Orin",
        "allegiance",
        "Master Orin died of fever during the winter famine.",
        "The acolytes laid a wreath upon Master Orin's tomb.",
        "entailment",
    ),
    (
        "Master Orin",
        "allegiance",
        "Master Orin died of fever during the winter famine.",
        "The royal library held seven hundred leather-bound volumes.",
        "neutral",
    ),
    # 6. World Magic Rules & Constraints
    (
        "The Sunstone",
        "world_rule",
        "The Sunstone loses all magical power whenever submerged in saltwater.",
        "Deep beneath the ocean waves, The Sunstone blazed with blinding fire.",
        "contradiction",
    ),
    (
        "The Sunstone",
        "world_rule",
        "The Sunstone loses all magical power whenever submerged in saltwater.",
        "Once dropped into the harbor, The Sunstone went completely dark and inert.",
        "entailment",
    ),
    (
        "The Sunstone",
        "world_rule",
        "The Sunstone loses all magical power whenever submerged in saltwater.",
        "Merchants traded spices along the eastern docks.",
        "neutral",
    ),
    # 7. Lineage & Kinship
    (
        "Prince Adaeron",
        "allegiance",
        "Prince Adaeron was the only child of Queen Evelyn.",
        "Prince Adaeron argued with his younger brother over the inheritance.",
        "contradiction",
    ),
    (
        "Prince Adaeron",
        "allegiance",
        "Prince Adaeron was the only child of Queen Evelyn.",
        "Having no brothers or sisters, Prince Adaeron stood as sole heir to Queen Evelyn.",
        "entailment",
    ),
    (
        "Prince Adaeron",
        "allegiance",
        "Prince Adaeron was the only child of Queen Evelyn.",
        "Prince Adaeron practiced archery in the courtyard at dawn.",
        "neutral",
    ),
    # 8. Mounts & Animal Companions
    (
        "Shadowfax",
        "inventory_item",
        "Shadowfax is a pure white stallion bred in the northern plains.",
        "The rider patted Shadowfax's jet-black coat before mounting.",
        "contradiction",
    ),
    (
        "Shadowfax",
        "inventory_item",
        "Shadowfax is a pure white stallion bred in the northern plains.",
        "Shadowfax's snow-white mane gleamed in the moonlight.",
        "entailment",
    ),
    (
        "Shadowfax",
        "inventory_item",
        "Shadowfax is a pure white stallion bred in the northern plains.",
        "The stablehands brought fresh oats at dusk.",
        "neutral",
    ),
    # 9. Literacy & Skills
    (
        "Bramwell",
        "physical_trait",
        "Bramwell was born blind and has never been able to see.",
        "Bramwell squinted across the valley to read the distant banner.",
        "contradiction",
    ),
    (
        "Bramwell",
        "physical_trait",
        "Bramwell was born blind and has never been able to see.",
        "Unable to see the approaching riders, Bramwell listened to their hoofbeats.",
        "entailment",
    ),
    (
        "Bramwell",
        "physical_trait",
        "Bramwell was born blind and has never been able to see.",
        "Bramwell warmed his hands beside the hearth.",
        "neutral",
    ),
    # 10. Travel Distance & Chronology
    (
        "Port Veridia",
        "location",
        "Port Veridia lies a full month's sea voyage from the capital.",
        "After a brief morning carriage ride from the capital, the envoy arrived in Port Veridia by noon.",
        "contradiction",
    ),
    (
        "Port Veridia",
        "location",
        "Port Veridia lies a full month's sea voyage from the capital.",
        "The galleon sailed for thirty days from the capital before sighting Port Veridia.",
        "entailment",
    ),
    (
        "Port Veridia",
        "location",
        "Port Veridia lies a full month's sea voyage from the capital.",
        "Taxes on imported silk were raised by the harbor master.",
        "neutral",
    ),
]

ENTITY_VARIATIONS = [
    (
        "Ser Garrick Dayne",
        "Captain Thorne",
        "Lady Mira",
        "Archmage Solis",
        "Warden Marek",
    ),
    ("Lord Belmont", "Duke Cassian", "Baron Elovien", "Ser Rowan", "General Corvus"),
    (
        "Lady Lyria",
        "Countess Aredith",
        "Dame Isolde",
        "Princess Sera",
        "Mistress Brenna",
    ),
    (
        "Citadel of Snowpoint",
        "Fortress of Ironhold",
        "Keep of Dawnspire",
        "Bastion of Stormcrag",
        "Tower of Ashvale",
    ),
    (
        "Master Orin",
        "Scholar Vesper",
        "Brother Lucian",
        "Chancellor Torin",
        "Seeress Nyx",
    ),
    (
        "The Sunstone",
        "The Starshard",
        "The Ember Crown",
        "The Frost Orb",
        "The Dawn Relic",
    ),
    ("Prince Adaeron", "Lord Julian", "Heir Dorian", "Duke Cedric", "Count Lucian"),
    ("Shadowfax", "Silverwind", "Snowdrift", "Ivory", "Frostmane"),
    ("Bramwell", "Old Toben", "Minstrel Pip", "Tanner Rolf", "Hermit Jonas"),
    (
        "Port Veridia",
        "Harbor of Solace",
        "Bay of Whispers",
        "Cove of Mirages",
        "Anchorage of Dawn",
    ),
]


def generate_150_pairs(output_path: str = "data/benchmark_pairs.jsonl") -> None:
    random.seed(42)
    records = []

    for group_idx in range(5):
        for template_idx, (base_ent, cat, premise, hyp, label) in enumerate(
            SEED_TEMPLATES
        ):
            replacement_ent = ENTITY_VARIATIONS[template_idx // 3][group_idx]
            p_text = premise.replace(base_ent, replacement_ent)
            h_text = hyp.replace(base_ent, replacement_ent)
            records.append(
                {
                    "id": f"pair_{len(records) + 1:03d}",
                    "entity": replacement_ent,
                    "category": cat,
                    "premise": p_text,
                    "hypothesis": h_text,
                    "label": label,
                }
            )

    random.shuffle(records)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"Generated {len(records)} labeled narrative pairs -> {output_path}")


if __name__ == "__main__":
    generate_150_pairs()

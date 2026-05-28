from __future__ import annotations

import random
from datetime import datetime, timedelta

from complaint_router.officers import CATEGORY_TO_DEPARTMENT, default_officers
from complaint_router.schemas import ComplaintRecord, MediaAttachment, MediaType, Priority


CATEGORY_TEMPLATES = {
    "water_leakage": [
        "Water pipeline is leaking near {place} and road is getting flooded.",
        "{place} ke paas pipe leak ho raha hai, paani sadak par bhar gaya hai.",
        "{place} के पास पानी की पाइप टूट गई है और लगातार रिसाव हो रहा है।",
    ],
    "sewage_overflow": [
        "Sewage is overflowing from the drain near {place}, smell is unbearable.",
        "Nali ka ganda paani {place} par bahar aa raha hai.",
        "{place} में सीवर ओवरफ्लो हो रहा है और बीमारी का खतरा है।",
    ],
    "water_contamination": [
        "Tap water in {place} is dirty and smells bad.",
        "{place} me peene ka paani ganda aa raha hai.",
        "{place} में नल का पानी दूषित और बदबूदार है।",
    ],
    "power_outage": [
        "There has been no electricity in {place} since last night.",
        "{place} me kal raat se bijli nahi hai.",
        "{place} में पूरी रात से बिजली बंद है।",
    ],
    "street_light": [
        "Street lights are not working near {place}; it is unsafe at night.",
        "{place} ke street light band hain, raat me andhera rehta hai.",
        "{place} की स्ट्रीट लाइट खराब है।",
    ],
    "electrical_hazard": [
        "Electric pole near {place} is sparking and wires are exposed.",
        "{place} me khamba spark kar raha hai, taar khule hue hain.",
        "{place} पर बिजली के तार खुले हैं और चिंगारी निकल रही है।",
    ],
    "garbage_collection": [
        "Garbage has not been collected from {place} for many days.",
        "{place} par kachra jama hai aur safai nahi hui.",
        "{place} में कई दिनों से कचरा नहीं उठा है।",
    ],
    "mosquito_breeding": [
        "Stagnant water and garbage near {place} are causing mosquitoes.",
        "{place} me machhar bahut ho gaye hain, paani jama hai.",
        "{place} में जमा पानी से मच्छर बढ़ रहे हैं।",
    ],
    "public_toilet": [
        "Public toilet near {place} is dirty and unusable.",
        "{place} ka public toilet bahut ganda hai.",
        "{place} का सार्वजनिक शौचालय साफ नहीं है।",
    ],
    "pothole": [
        "Large pothole on the road near {place} is causing accidents.",
        "{place} ki sadak par bada gaddha hai.",
        "{place} के पास सड़क में बड़ा गड्ढा है।",
    ],
    "traffic_signal": [
        "Traffic signal at {place} is not working.",
        "{place} ka traffic signal kharab hai.",
        "{place} का ट्रैफिक सिग्नल बंद है।",
    ],
    "footpath_damage": [
        "Footpath near {place} is broken and pedestrians cannot walk safely.",
        "{place} ka footpath toot gaya hai.",
        "{place} का फुटपाथ क्षतिग्रस्त है।",
    ],
    "health_hazard": [
        "Open waste near {place} may cause disease outbreak.",
        "{place} me gandagi se bimari fail sakti hai.",
        "{place} में गंदगी से स्वास्थ्य खतरा है।",
    ],
    "food_safety": [
        "Food vendor near {place} is selling stale food and people fell sick.",
        "{place} par kharab khana becha ja raha hai.",
        "{place} में दूषित खाना बिक रहा है।",
    ],
    "animal_bite": [
        "Stray dog bite reported near {place}; children are scared.",
        "{place} me awara kutte ne kaata hai.",
        "{place} में आवारा कुत्ते के काटने की शिकायत है।",
    ],
    "fire_safety": [
        "Fire risk at {place} due to blocked emergency exit and loose wiring.",
        "{place} me aag ka khatra hai, emergency exit blocked hai.",
        "{place} में आग लगने का जोखिम है।",
    ],
    "unsafe_building": [
        "Old building near {place} has cracks and may collapse.",
        "{place} ki purani building me darar hai.",
        "{place} की इमारत असुरक्षित लग रही है।",
    ],
    "noise_complaint": [
        "Loud noise from {place} continues late night.",
        "{place} par raat bhar zyada shor hota hai.",
        "{place} से रात में बहुत शोर आता है।",
    ],
}

PLACES = ["market", "school", "bus stand", "ward 12", "main road", "hospital gate", "park", "metro station"]
ZONES = ["north", "south", "east", "west", "central"]
LANGUAGE_BY_TEMPLATE_INDEX = ["en", "hi", "hi"]
URGENT_WORDS = ["children", "hospital", "accident", "sparking", "disease", "fire", "collapse", "unsafe"]


def priority_for(category: str, text: str) -> Priority:
    if category in {"electrical_hazard", "fire_safety", "unsafe_building", "animal_bite", "water_contamination"}:
        return Priority.HIGH
    if any(word in text.lower() for word in URGENT_WORDS):
        return Priority.HIGH
    if category in {"power_outage", "sewage_overflow", "pothole", "health_hazard", "food_safety"}:
        return Priority.MEDIUM
    return Priority.LOW


def eta_for(category: str, priority: Priority, rng: random.Random) -> float:
    base_by_department = {
        "water": 3.0,
        "electricity": 2.0,
        "sanitation": 2.5,
        "roads": 5.0,
        "health": 2.0,
        "public_safety": 1.5,
    }
    base = base_by_department[CATEGORY_TO_DEPARTMENT[category]]
    priority_factor = {Priority.HIGH: 0.65, Priority.MEDIUM: 1.0, Priority.LOW: 1.45}[priority]
    return round(max(1.0, base * priority_factor + rng.uniform(-0.45, 0.75)), 1)


def generate_synthetic_complaints(n: int = 600, seed: int = 7) -> list[ComplaintRecord]:
    rng = random.Random(seed)
    officers = default_officers()
    complaints: list[ComplaintRecord] = []
    categories = list(CATEGORY_TEMPLATES)
    for index in range(n):
        category = rng.choice(categories)
        template_index = rng.randrange(len(CATEGORY_TEMPLATES[category]))
        place = rng.choice(PLACES)
        text = CATEGORY_TEMPLATES[category][template_index].format(place=place)
        if rng.random() < 0.18:
            text += " Please send someone urgently."
        language = LANGUAGE_BY_TEMPLATE_INDEX[template_index]
        priority = priority_for(category, text)
        department = CATEGORY_TO_DEPARTMENT[category]
        candidates = [officer for officer in officers if officer.department == department]
        assigned = rng.choice(candidates)
        attachments: list[MediaAttachment] = []
        if rng.random() < 0.25:
            attachments.append(
                MediaAttachment(
                    media_type=MediaType.AUDIO,
                    transcript=f"Caller says: {text}",
                    duration_seconds=rng.uniform(12, 90),
                    language=language,
                )
            )
        if rng.random() < 0.10:
            attachments.append(
                MediaAttachment(
                    media_type=MediaType.VIDEO,
                    transcript=f"Video shows {category.replace('_', ' ')} at {place}.",
                    duration_seconds=rng.uniform(15, 120),
                    language=language,
                )
            )
        complaints.append(
            ComplaintRecord(
                complaint_id=f"CMP-{index + 1:05d}",
                submitted_at=datetime.now() - timedelta(days=rng.randint(0, 120)),
                text=text,
                language=language,
                zone=rng.choice(ZONES),
                channel=rng.choice(["web", "mobile", "phone", "kiosk"]),
                attachments=attachments,
                category=category,
                assigned_officer_id=assigned.officer_id,
                priority=priority,
                eta_days=eta_for(category, priority, rng),
                status=rng.choice(["open", "in_progress", "resolved"]),
            )
        )
    return complaints

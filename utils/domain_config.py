"""Declarative domain profiles for diplomatic and policy document analysis."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from utils.country_config import COUNTRIES, COUNTRY_PAIRS

DIPLOMACY_ISSUE_KEYWORDS = {
    "human_rights": ["human rights", "rights", "freedom", "civil society", "inclusion", "dignity"],
    "climate": ["climate", "net zero", "decarbon", "renewable", "green", "emission", "sustainability"],
    "migration": ["migration", "migrant", "mobility", "visa", "diaspora", "consular"],
    "aid": ["aid", "assistance", "grant", "development cooperation", "capacity building", "relief"],
    "security": ["security", "defense", "defence", "military", "strategic", "deterrence", "maritime"],
    "economy": ["trade", "investment", "economy", "economic", "infrastructure", "supply chain", "market"],
    "technology": ["technology", "digital", "cyber", "ai", "semiconductor", "innovation"],
    "health": ["health", "pandemic", "medical", "public health", "vaccine"],
}

EQUITY_REGION_KEYWORDS = {
    "global_south": ["global south", "developing countries", "least developed", "ldc"],
    "indo_pacific": ["indo-pacific", "maritime", "sea lanes", "quad", "asean"],
    "south_asia": ["south asia", "indian ocean", "bay of bengal", "nepal", "bangladesh", "sri lanka"],
    "east_asia": ["east asia", "japan", "korea", "china", "pacific"],
}

EQUITY_COMMUNITY_KEYWORDS = {
    "women_gender": ["women", "gender", "girls", "gender equality"],
    "children_youth": ["children", "youth", "students", "young people"],
    "workers_livelihoods": ["workers", "jobs", "livelihood", "employment", "labor", "labour"],
    "migrants_diaspora": ["migrant", "diaspora", "expatriate", "visa holders", "consular"],
    "vulnerable_groups": ["vulnerable", "marginalized", "marginalised", "displaced", "refugee"],
}

UP_DISTRICTS = [
    "Agra", "Aligarh", "Ambedkar Nagar", "Amethi", "Amroha", "Auraiya", "Ayodhya",
    "Azamgarh", "Baghpat", "Bahraich", "Ballia", "Balrampur", "Banda", "Barabanki",
    "Bareilly", "Basti", "Bhadohi", "Bijnor", "Budaun", "Bulandshahr", "Chandauli",
    "Chitrakoot", "Deoria", "Etah", "Etawah", "Farrukhabad", "Fatehpur", "Firozabad",
    "Gautam Buddha Nagar", "Ghaziabad", "Ghazipur", "Gonda", "Gorakhpur", "Hamirpur",
    "Hapur", "Hardoi", "Hathras", "Jalaun", "Jaunpur", "Jhansi", "Kannauj",
    "Kanpur Dehat", "Kanpur Nagar", "Kasganj", "Kaushambi", "Kushinagar", "Lakhimpur Kheri",
    "Lalitpur", "Lucknow", "Maharajganj", "Mahoba", "Mainpuri", "Mathura", "Mau",
    "Meerut", "Mirzapur", "Moradabad", "Muzaffarnagar", "Pilibhit", "Pratapgarh",
    "Prayagraj", "Rae Bareli", "Rampur", "Saharanpur", "Sambhal", "Sant Kabir Nagar",
    "Shahjahanpur", "Shamli", "Shravasti", "Siddharthnagar", "Sitapur", "Sonbhadra",
    "Sultanpur", "Unnao", "Varanasi",
]

UP_DISTRICT_ALIASES = {
    "allahabad": "Prayagraj",
    "faizabad": "Ayodhya",
    "noida": "Gautam Buddha Nagar",
    "r ae bareli": "Rae Bareli",
    "raebareli": "Rae Bareli",
    "sant ravidas nagar": "Bhadohi",
    # Devanagari aliases covering all 75 Uttar Pradesh districts
    "आगरा": "Agra",
    "अलीगढ़": "Aligarh",
    "अंबेडकर नगर": "Ambedkar Nagar",
    "अमेठी": "Amethi",
    "अमरोहा": "Amroha",
    "औरैया": "Auraiya",
    "अयोध्या": "Ayodhya",
    "फैजाबाद": "Ayodhya",
    "आजमगढ़": "Azamgarh",
    "बागपत": "Baghpat",
    "बहराइच": "Bahraich",
    "बलिया": "Ballia",
    "बलरामपुर": "Balrampur",
    "बांदा": "Banda",
    "बाराबंकी": "Barabanki",
    "बरेली": "Bareilly",
    "बस्ती": "Basti",
    "भदोही": "Bhadohi",
    "संत रविदास नगर": "Bhadohi",
    "बिजनौर": "Bijnor",
    "बदायूं": "Budaun",
    "बुलंदशहर": "Bulandshahr",
    "चंदौली": "Chandauli",
    "चित्रकूट": "Chitrakoot",
    "देवरिया": "Deoria",
    "एटा": "Etah",
    "इटावा": "Etawah",
    "फर्रुखाबाद": "Farrukhabad",
    "फतेहपुर": "Fatehpur",
    "फिरोजाबाद": "Firozabad",
    "गौतम बुद्ध नगर": "Gautam Buddha Nagar",
    "नोएडा": "Gautam Buddha Nagar",
    "गाजियाबाद": "Ghaziabad",
    "गाजीपुर": "Ghazipur",
    "गोंडा": "Gonda",
    "गोरखपुर": "Gorakhpur",
    "हमीरपुर": "Hamirpur",
    "हापुड़": "Hapur",
    "हरदोई": "Hardoi",
    "हाथरस": "Hathras",
    "जालौन": "Jalaun",
    "जौनपुर": "Jaunpur",
    "झांसी": "Jhansi",
    "कन्नौज": "Kannauj",
    "कानपुर देहात": "Kanpur Dehat",
    "कानपुर नगर": "Kanpur Nagar",
    "कानपुर": "Kanpur Nagar",
    "कासगंज": "Kasganj",
    "कौशांबी": "Kaushambi",
    "कुशीनगर": "Kushinagar",
    "लखीमपुर खीरी": "Lakhimpur Kheri",
    "ललितपुर": "Lalitpur",
    "लखनऊ": "Lucknow",
    "महाराजगंज": "Maharajganj",
    "महराजगंज": "Maharajganj",
    "महोबा": "Mahoba",
    "मैनपुरी": "Mainpuri",
    "मथुरा": "Mathura",
    "मऊ": "Mau",
    "मेरठ": "Meerut",
    "मिर्जापुर": "Mirzapur",
    "मुरादाबाद": "Moradabad",
    "मुजफ्फरनगर": "Muzaffarnagar",
    "पीलीभीत": "Pilibhit",
    "प्रतापगढ़": "Pratapgarh",
    "प्रयागराज": "Prayagraj",
    "इलाहाबाद": "Prayagraj",
    "रायबरेली": "Rae Bareli",
    "रामपुर": "Rampur",
    "सहारनपुर": "Saharanpur",
    "संभल": "Sambhal",
    "संत कबीर नगर": "Sant Kabir Nagar",
    "शाहजहांपुर": "Shahjahanpur",
    "शामली": "Shamli",
    "श्रावस्ती": "Shravasti",
    "सिद्धार्थनगर": "Siddharthnagar",
    "सीतापुर": "Sitapur",
    "सोनभद्र": "Sonbhadra",
    "सुल्तानपुर": "Sultanpur",
    "उन्नाव": "Unnao",
    "वाराणसी": "Varanasi",
}

UP_DEPARTMENTS = [
    "MSME and Export Promotion Department",
    "Urban Development Department",
    "Agriculture Department",
    "Planning Department",
]

UP_ISSUING_AGENCIES = [
    "Government of Uttar Pradesh",
    "Secretariat Administration Department",
    "Directorate of Industries",
    "Nagar Nigam",
    "State Transformation Commission",
]

PSU_ISSUING_AGENCIES = [
    "Central Electricity Authority",
    "Central Electricity Regulatory Commission",
    "Ministry of Power",
    "Ministry of New and Renewable Energy",
]

UP_ISSUE_KEYWORDS = {
    "welfare_subsidy": [
        "subsidy", "grant", "beneficiary", "beneficiaries", "incentive", "relief",
        "financial assistance", "benefit", "लाभार्थी", "अनुदान", "सब्सिडी", "आर्थिक सहायता",
    ],
    "regulatory_compliance": [
        "compliance", "inspection", "audit", "shall", "mandatory", "eligibility",
        "reporting", "penalty", "अनुपालन", "निरीक्षण", "अनिवार्य", "पात्रता", "दंड",
    ],
    "agriculture": ["agriculture", "farmer", "crop", "irrigation", "कृषि", "किसान", "फसल", "सिंचाई"],
    "urban_development": ["urban development", "municipal", "smart city", "नगर विकास", "नगर निगम", "स्मार्ट सिटी"],
    "msme": ["msme", "micro enterprise", "small enterprise", "सूक्ष्म", "लघु उद्यम", "एमएसएमई"],
    "planning": ["planning department", "state planning", "योजना विभाग", "राज्य योजना"],
}

PSU_ISSUE_KEYWORDS = {
    "capex_infrastructure": [
        "capex", "capital expenditure", "infrastructure", "transmission", "distribution",
        "grid", "generation", "capital investment", "पूंजीगत व्यय", "अवसंरचना", "पारेषण",
    ],
    "tariff_environment_compliance": [
        "tariff", "environmental compliance", "emissions", "environment clearance",
        "renewable purchase obligation", "rpo", "pollution", "पर्यावरण अनुपालन", "टैरिफ",
    ],
    "power_regulation": ["cerc", "cea", "ministry of power", "electricity act", "विद्युत अधिनियम"],
    "renewables": ["renewable", "solar", "wind", "green hydrogen", "नवीकरणीय", "सौर", "पवन"],
}

DOMAIN_PROFILES: dict[str, dict[str, Any]] = {
    "diplomacy": {
        "id": "diplomacy",
        "name": "Bilateral Diplomacy",
        "status": "active",
        "tagging_enabled": True,
        "analysis_enabled": True,
        "languages": ["en"],
        "country_pairs": list(COUNTRY_PAIRS),
        "countries": deepcopy(COUNTRIES),
        "issue_keywords": DIPLOMACY_ISSUE_KEYWORDS,
        "equity_region_keywords": EQUITY_REGION_KEYWORDS,
        "equity_community_keywords": EQUITY_COMMUNITY_KEYWORDS,
        "districts": [],
        "district_aliases": {},
        "agencies": [],
    },
    "up_state_policy": {
        "id": "up_state_policy",
        "name": "Uttar Pradesh State Policy",
        "status": "planned",
        "tagging_enabled": True,
        "analysis_enabled": False,
        "languages": ["en", "hi"],
        "country_pairs": [],
        "issue_keywords": UP_ISSUE_KEYWORDS,
        "equity_region_keywords": {},
        "equity_community_keywords": {},
        "districts": UP_DISTRICTS,
        "district_aliases": UP_DISTRICT_ALIASES,
        "departments": UP_DEPARTMENTS,
        "agencies": UP_ISSUING_AGENCIES,
        "hindi_phrase_terms": ["उत्तर प्रदेश एमएसएमई नीति", "वित्तीय स्वीकृति"],
    },
    "psu_regulatory": {
        "id": "psu_regulatory",
        "name": "PSU Energy and Infrastructure Regulation",
        "status": "planned",
        "tagging_enabled": True,
        "analysis_enabled": False,
        "languages": ["en", "hi"],
        "country_pairs": [],
        "issue_keywords": PSU_ISSUE_KEYWORDS,
        "equity_region_keywords": {},
        "equity_community_keywords": {},
        "districts": [],
        "district_aliases": {},
        "agencies": PSU_ISSUING_AGENCIES,
    },
}


def get_domain_profile(profile_id: str = "diplomacy") -> dict[str, Any]:
    """Return a defensive copy of a known analysis profile."""
    try:
        return deepcopy(DOMAIN_PROFILES[profile_id])
    except KeyError as exc:
        supported = ", ".join(DOMAIN_PROFILES)
        raise ValueError(f"Unknown domain profile {profile_id!r}. Supported profiles: {supported}") from exc

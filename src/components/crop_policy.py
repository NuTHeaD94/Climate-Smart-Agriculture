"""Permanent supported-crop policy and temporary review-year policy."""

from typing import Dict, Iterable, List


SUPPORTED_CROPS: List[str] = [
    "RICE",
    "JOWAR",
    "MAIZE",
    "WHEAT",
    "URAD",
    "MOONG(GREEN GRAM)",
    "ONION",
    "POTATO",
]

CROP_ALIASES: Dict[str, str] = {
    "RICE": "RICE",
    "PADDY": "RICE",
    "JOWAR": "JOWAR",
    "SORGHUM": "JOWAR",
    "MAIZE": "MAIZE",
    "CORN": "MAIZE",
    "WHEAT": "WHEAT",
    "URAD": "URAD",
    "URAD GRAM": "URAD",
    "BLACK GRAM": "URAD",
    "MOONG(GREEN GRAM)": "MOONG(GREEN GRAM)",
    "MOONG": "MOONG(GREEN GRAM)",
    "MOONG (GREEN GRAM)": "MOONG(GREEN GRAM)",
    "GREEN GRAM": "MOONG(GREEN GRAM)",
    "ONION": "ONION",
    "POTATO": "POTATO",
}

DISPLAY_CROP_NAMES: Dict[str, str] = {
    "RICE": "Rice",
    "JOWAR": "Jowar",
    "MAIZE": "Maize",
    "WHEAT": "Wheat",
    "URAD": "Urad Gram",
    "MOONG(GREEN GRAM)": "Moong (Green Gram)",
    "ONION": "Onion",
    "POTATO": "Potato",
}

REVIEW_YEAR_OFFSET: int = 8
REVIEW_YEAR_MIN: int = 2005
REVIEW_YEAR_MAX: int = 2022


def normalize_crop_name(value: object) -> str:
    text = str(value).strip().upper()
    text = " ".join(text.replace("-", " ").replace("_", " ").split())
    text = text.replace("MOONG (GREEN GRAM)", "MOONG(GREEN GRAM)")
    return CROP_ALIASES.get(text, text)


def supported_crop_names(values: Iterable[object]) -> List[str]:
    normalized = {normalize_crop_name(value) for value in values}
    return [
        crop
        for crop in SUPPORTED_CROPS
        if crop in normalized
    ]

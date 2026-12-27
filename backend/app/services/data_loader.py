
import json
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[3]

# Dataset directory
DATASET_DIR = BASE_DIR / "dataset" / "twiggy_genie_v1"


def load_restaurants():
    file_path = DATASET_DIR / "restaurants.json"

    with open(file_path, "r", encoding="utf-8") as file:
        restaurants = json.load(file)

    return restaurants
def load_dishes():
    file_path = DATASET_DIR / "dishes.json"

    with open(file_path, "r", encoding="utf-8") as file:
        dishes = json.load(file)

    return dishes
def load_intents():
    file_path = DATASET_DIR / "intents.json"

    with open(file_path, "r", encoding="utf-8") as file:
        intents = json.load(file)

    return intents
def load_all_data():
    return {
        "restaurants": load_restaurants(),
        "dishes": load_dishes(),
        "intents": load_intents()
    }
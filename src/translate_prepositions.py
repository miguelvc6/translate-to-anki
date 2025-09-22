"""Translate German vocabulary into Spanish Anki deck format."""

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

SOURCE_FILE = Path("data/input/prapositionen.xlsx")
OUTPUT_FILE = Path("data/output/translations.csv")
SHEET_NAMES = ("01", "02", "03", "04")
COLUMN_RENAMES = {
    "Nomen": "Noun",
    "Adjektiv": "Adjective",
    "PrAposition": "Preposition",
    "Kasus": "Case",
}
TOKEN_PRIORITY = ("Verb", "Noun", "Adjective")

TRANSLATE_PROMPT = """
Eres un traductor de aleman a espanol especializado en crear material para estudiar vocabulario con Anki.
Se te proporcionara una palabra en aleman y debes devolver sus traducciones al espanol utilizando el siguiente formato:

- Mantener solo traducciones utiles para un estudiante de aleman.
- Si existen varias traducciones relevantes, devolverlas separadas por punto y coma ";".
- Usar una unica linea por palabra, sin explicaciones adicionales, para integrar el resultado directamente en un mazo de Anki.

Ejemplos:
der Tisch -> la mesa
laufen -> correr; andar
aufstehen -> levantarse
schnell -> rapido; veloz
wirklich -> realmente; de verdad
"""


def load_source_data(excel_path: Path, sheet_names: Iterable[str]) -> pd.DataFrame:
    """Read the configured sheets from the Excel source and standardize column names."""
    frames = [pd.read_excel(excel_path, sheet_name=name) for name in sheet_names]
    combined = pd.concat(frames, ignore_index=True)
    return combined.rename(columns=COLUMN_RENAMES)


def normalize_token(value: object) -> Optional[str]:
    if pd.isna(value):
        return None

    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None

    return text


def pick_token(
    row: pd.Series, columns: Iterable[str] = TOKEN_PRIORITY
) -> Optional[str]:
    """Return the first non-empty token based on the configured priority."""
    for column in columns:
        if column not in row:
            continue
        candidate = normalize_token(row[column])
        if candidate:
            return candidate
    return None


def collect_unique_tokens(df: pd.DataFrame) -> List[str]:
    """Collect the first occurrence of tokens following the priority order."""
    seen: set[str] = set()
    tokens: List[str] = []

    for _, row in df.iterrows():
        token = pick_token(row)
        if not token or token in seen:
            continue
        seen.add(token)
        tokens.append(token)

    return tokens


def translate_word(word: str, client: OpenAI) -> str:
    response = client.responses.create(
        model="gpt-5-mini",
        input=[
            {"role": "system", "content": TRANSLATE_PROMPT},
            {"role": "user", "content": word},
        ],
    )

    output_text = getattr(response, "output_text", "").strip()
    if not output_text:
        return ""

    translated = output_text.split("->")[-1].strip()
    return translated or output_text


def translate_tokens(tokens: Iterable[str], client: OpenAI) -> Dict[str, str]:
    translations: Dict[str, str] = {}
    for token in tqdm(tokens, total=len(tokens), desc="Translating tokens"):
        translations[token] = translate_word(token, client)
    return translations


def build_output_frame(translations: Dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [(german, spanish) for german, spanish in translations.items()],
        columns=["German", "Spanish"],
    )


def main() -> None:
    load_dotenv()
    client = OpenAI()

    source_df = load_source_data(SOURCE_FILE, SHEET_NAMES)
    tokens = collect_unique_tokens(source_df)
    translations = translate_tokens(tokens, client)

    build_output_frame(translations).to_csv(OUTPUT_FILE, index=False)


if __name__ == "__main__":
    main()

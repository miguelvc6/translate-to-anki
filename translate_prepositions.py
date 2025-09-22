import openai
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

df = pd.DataFrame(columns=["Verb", "Nomen", "Adjektiv", "Präposition", "Kasus"])
for sheet_name in ["01", "02", "03", "04"]:
    df = pd.concat([df, pd.read_excel("prapositionen.xlsx", sheet_name=sheet_name)])

df = df.rename(
    columns={"Nomen": "Name", "Adjektiv": "Adj", "Präposition": "Prep", "Kasus": "Case"}
).reset_index(drop=True)

TRANSLATE_PROMPT = """
Eres un traductor de alemán a español especializado en la creación de material para aprender vocabulario con Anki. 
Se te dará una palabra en alemán y debes devolver sus traducciones en español con el siguiente formato:

- Mantén solo traducciones útiles para un estudiante de alemán (evita acepciones arcaicas o extremadamente raras).
- Si existen varias traducciones relevantes, devuélvelas separadas por punto y coma ";". 
- Usa una línea única por palabra, sin explicaciones adicionales, para que pueda integrarse directamente en un deck de Anki.

Ejemplos:
der Tisch -> la mesa
laufen -> correr; andar
aufstehen -> levantarse
schnell -> rápido; veloz
wirklich -> realmente; de verdad
"""


from openai import OpenAI

client = OpenAI()


def translate_word(word: str) -> str:
    response = client.responses.create(
        model="gpt-5-mini",
        input=[
            {"role": "system", "content": TRANSLATE_PROMPT},
            {"role": "user", "content": word},
        ],
    )

    return response.output_text.split("->")[-1].strip()


# We want to translate only one value per row, considering the following priority: verb > noun > adv
# Some word might be duplicated in consecutive rows
seen = set()
translations = {}


def pick_token(verb, noun, adv):
    """Return the first non-empty token by priority verb > noun > adv."""
    for x in (verb, noun, adv):
        if pd.notna(x):
            s = str(x).strip()
            if s and s.lower() != "nan":
                return s
    return None


for _, verb, noun, adv, _, _ in df.itertuples():
    token = pick_token(verb, noun, adv)
    if token is None:
        continue
    if token in seen:
        continue
    seen.add(token)
    translations[token] = translate_word(token)

translation = pd.DataFrame.from_dict(data=translations, columns=["German", "Spanish"])
translation.to_csv("translations.csv")

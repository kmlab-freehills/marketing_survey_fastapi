import os
import json
import asyncio
import logging
import re
from typing import List, Optional, Literal, Union, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from urllib.parse import urlparse

# ---- Google GenAI (new SDK) ----
from google import genai
from google.genai import types

# ======================
# Logging
# ======================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("market")

# ======================
# Env & Client
# ======================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is not set")

client = genai.Client(api_key=GEMINI_API_KEY, http_options={"timeout": 60_000})

# ======================
# FastAPI
# ======================
app = FastAPI(title="Market Research Extractor (Gemini + Search Grounding)",
              response_model=Dict[str, Any])

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ======================
# Models (API Request)
# ======================
class ExtractRequest(BaseModel):
    product_or_service: str = Field(..., description="対象製品・サービス")
    region: str = Field("Global", description="対象地域")
    currency: Literal["USD", "JPY", "EUR"] = "USD"
    years_hint: Optional[str] = Field(None, description="年代ヒント")
    target_unit: str = Field("億ドル", description="正規化後の単位")
    max_reports: int = Field(10, ge=1, le=30, description="探索レポート上限")


# ======================
# Unit conversion helper (強化版)
# ======================


def clean_value(val: Union[float, str]) -> float:
    """LLMが文字列で数値を返してきた場合のクリーニング"""
    if isinstance(val, (float, int)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.replace(",", "").strip())
        except ValueError:
            return 0.0
    return 0.0


def get_scale_multiplier(unit_str: str) -> float:
    """単位文字列からスケール乗数 (Million, Billionなど) を抽出する"""
    unit_lower = unit_str.lower()

    # 兆 (Trillion)
    if any(k in unit_lower for k in ["trillion", "兆"]):
        return 1e12
    # 10億 (Billion)
    elif any(k in unit_lower for k in ["billion", "bn", "十億"]):
        return 1e9
    # 億 (Hundred Million / 日本語の「億」に対応)
    elif "億" in unit_lower:
        return 1e8
    # 100万 (Million)
    elif any(k in unit_lower for k in ["million", "mn", "百万"]):
        return 1e6
    # 1000 (Thousand)
    elif any(k in unit_lower for k in ["thousand", "k", "千"]):
        return 1e3

    # スケールが見つからない場合は1 (基本単位/単なるドル)
    return 1.0


def to_target_unit(value: float, src_unit: str, dst_unit: str) -> float:
    """
    ソース値とソース単位を、目標単位（例: 億ドル）に変換する。
    スケールを乗算し、目標単位に合わせて除算する。
    """

    # 1. ソース単位からスケール乗数を取得
    scale_multiplier = get_scale_multiplier(src_unit)

    # 2. 基本単位（ドル/円）に変換
    base_value = value * scale_multiplier

    # 3. 目標単位（dst_unit）に変換する

    # 目標単位のスケールを検出 (例: '億ドル' -> 億 -> 1e8)
    dst_scale_str = dst_unit.lower().replace("ドル", "").replace("円", "").strip()
    dst_multiplier = get_scale_multiplier(dst_scale_str)

    if dst_multiplier <= 0.0:
        # 目標単位にスケールがない場合（例: 'ドル'）
        dst_multiplier = 1.0

    # 目標単位に正規化
    normalized_value = base_value / dst_multiplier

    return normalized_value


# ======================
# Logic
# ======================

# ★ 修正箇所: notes抽出の必須化を強調したプロンプト ★
PROMPT_TEMPLATE = """\
You are an expert financial data extraction system. Your sole task is to extract all requested data points from the provided Google Search results using strict step-by-step reasoning.

- Product/Service: {product_or_service}
- Region: {region}
- Years hint: {years_hint}

**Strict Extraction Rules (Mandatory Step-by-Step Reasoning):**

1.  **SENTENCE IDENTIFICATION (Step 1):** For each year mentioned in the search results, you MUST first identify the single, complete sentence that most authoritatively states the market size, revenue, or shipment value in a financial unit (e.g., USD, JPY, EUR).
2.  **DATA EXTRACTION (Step 2) - UNIT INTEGRITY IS CRITICAL**: From the identified sentence (and ONLY the identified sentence):
    * Extract the **year** (e.g., 2025).
    * Extract the **value** as an exact number (e.g., "55.8").
    * **CRITICAL RULE:** The 'unit' field MUST capture the **full scale and currency** to prevent loss of magnitude. Do NOT drop scale terms like 'Billion', 'Million', 'Trillion'.
        * Correct Unit Example: "Billion USD", "Million JPY", "Trillion EUR"
3.  **VALIDATION & DISCARD (Step 3):**
    * If the extracted value is clearly a percentage, growth rate, or an unrealistically small number (e.g., "0", "3.6"), you MUST discard the entire entry and NOT output it in the JSON.
    * If a range is found, calculate the midpoint.
4.  **SOURCE QUOTATION (Step 4) - VERBATIM REQUIRED:** The identified source sentence MUST be included **verbatim** in the **'notes'** field for verification. This field is mandatory.
5.  **METADATA EXTRACTION (Step 5) - MANDATORY FIELDS:** In addition to the numerical data, you **MUST** extract the following details from the source document used in Step 1. These fields must not be empty unless the information is truly unavailable:
    * **url:** The source URL.
    * **title:** The title of the source report or page.
    * **region:** The region the data pertains to (use the search query region if the source does not specify).
    * **currency:** The currency mentioned (USD, JPY, EUR, etc.).
6.  **COMPLETENESS CHECK:** An entry is only valid if it contains all of: **year, value, unit, url, title, AND notes**. If any of these are missing, discard the entire entry.

Output JSON Structure MUST contain the 'entries' list. The structure of the JSON schema must be strictly adhered to:
(Omitted for brevity, but the JSON output format must be strictly adhered to: year, value, unit, url, title, region, currency, notes)
"""

grounding_tool = types.Tool(google_search=types.GoogleSearch())


def build_generation_config() -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        tools=[grounding_tool],
        temperature=0.1,
    )


def clean_json_string(text: str) -> str:
    """Markdownのコードブロックを除去する"""
    text = re.sub(r'^```json\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^```\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s*```$', '', text, flags=re.MULTILINE)
    return text.strip()


@app.post("/extract_market", response_model=Dict[str, Any])
async def extract_market(req: ExtractRequest):
    logger.info("HIT /extract_market %s", req.product_or_service)

    config = build_generation_config()

    def _call_gemini():
        return client.models.generate_content(
            model="gemini-2.5-flash",
            contents=PROMPT_TEMPLATE.format(
                product_or_service=req.product_or_service,
                region=req.region,
                years_hint=req.years_hint or "recent years",
            ),
            config=config,
        )

    try:
        resp = await asyncio.to_thread(_call_gemini)
    except Exception as e:
        logger.error(f"Gemini API Error: {e}")
        raise HTTPException(status_code=502,
                            detail="Upstream API failed (Gemini Error)")

    # JSONパースと構造チェック
    raw_data: Dict[str, Any] = None
    cleaned_text = clean_json_string(resp.text)

    try:
        data_dict = json.loads(cleaned_text)
        if "entries" not in data_dict or not isinstance(
                data_dict["entries"], list):
            raise ValueError("LLM response lacks the required 'entries' list.")
        raw_data = data_dict

    except (json.JSONDecodeError, ValueError) as e:
        logger.error(
            f"JSON Parsing failed or structure invalid. Text: {cleaned_text[:100]}... Error: {e}"
        )
        return {
            "product_or_service": req.product_or_service,
            "region": req.region,
            "target_unit": req.target_unit,
            "entries": []
        }

    # データ変換 (Dict -> Dict: 単位変換とタイトル補完)
    final_entries = []
    source_entries = raw_data.get("entries", [])

    for item in source_entries:
        try:
            val_raw = item.get("value", 0.0)
            unit_src = item.get("unit", "")

            # 数値のクリーニング
            val_float = clean_value(val_raw)

            # 単位変換
            norm_val = to_target_unit(val_float, unit_src, req.target_unit)

            # メタデータ処理
            entry_url = item.get("url", "")
            entry_title = item.get("title", "")

            # タイトル補完ロジック
            if not entry_title and entry_url:
                try:
                    parsed_url = urlparse(entry_url)
                    netloc = parsed_url.netloc
                    entry_title = netloc.replace("www.", "") or "Source Link"
                except Exception:
                    entry_title = "Source Link"
            elif not entry_title:
                entry_title = "No Title"

            if not entry_url:
                entry_title = "No Source URL"

            entry_region = item.get("region", "") or req.region
            entry_currency = item.get("currency", "") or req.currency

            # ★ ノートの取得 (notesが空の場合も空文字で取得)
            entry_notes = item.get("notes", "")

            # 結果辞書の生成
            final_entries.append({
                "year": item.get("year", 0),
                "value": norm_val,
                "unit": req.target_unit,
                "url": entry_url,
                "title": entry_title,
                "region": entry_region,
                "currency": entry_currency,
                "notes": entry_notes  # ノートフィールドを挿入
            })
        except Exception as e:
            logger.warning(
                f"Skipping entry due to conversion error or missing key: {item}, {e}"
            )
            continue

    # 年順にソート
    final_entries.sort(key=lambda x: x.get("year", 0))

    # FastAPIに辞書を返す
    return {
        "product_or_service": req.product_or_service,
        "region": req.region,
        "target_unit": req.target_unit,
        "entries": final_entries
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

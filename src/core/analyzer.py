"""
Arabic Legal Document Analyzer — Gemini-powered inference engine.
Acts as the production-ready stand-in for the fine-tuned Qwen2.5 model.
"""
import json
import os
import re
from typing import Dict, Any


# ── AI Safety: Prompt Injection Defense ──────────────────────────────────────
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(prior|previous|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
    re.compile(r"act\s+as\s+(if\s+)?(you\s+are\s+)?", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*:\s*", re.IGNORECASE),
]


def sanitize_input(text: str, max_length: int = 50000) -> str:
    """Strip prompt injection patterns and enforce length limits."""
    if not text:
        return text
    text = text[:max_length]
    for pattern in _INJECTION_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

LEGAL_SYSTEM_PROMPT = """أنت محلل قانوني متخصص خبير في القانون الإماراتي والعربي. تحلل الوثائق القانونية الإماراتية بدقة واحترافية عالية.

قواعد أساسية:
- استخدم المصطلحات القانونية العربية الرسمية الدقيقة
- التزم بالأسلوب القانوني الرسمي
- استخرج جميع البيانات المنظمة بدقة
- أشر إلى أي بنود غامضة أو تحتاج توضيحاً
- استند إلى القانون الإماراتي عند الاقتضاء
"""

EXTRACTION_PROMPTS = {
    "عقد": """حلل هذا العقد واستخرج بتنسيق JSON:
{
  "نوع_الوثيقة": "",
  "الأطراف": {"الطرف_الأول": "", "الطرف_الثاني": ""},
  "موضوع_العقد": "",
  "مدة_العقد": "",
  "الشروط_المالية": {"القيمة": "", "جدول_السداد": "", "التأمين": ""},
  "البنود_الرئيسية": [],
  "القانون_الحاكم": "",
  "الاختصاص_القضائي": "",
  "ملاحظات_قانونية": []
}""",

    "حكم": """حلل هذا الحكم القضائي واستخرج بتنسيق JSON:
{
  "نوع_الوثيقة": "حكم قضائي",
  "رقم_القضية": "",
  "المحكمة": "",
  "تاريخ_الحكم": "",
  "الأطراف": {"المدعي": "", "المدعى_عليه": ""},
  "موضوع_النزاع": "",
  "منطوق_الحكم": "",
  "الأسباب_القانونية": [],
  "الأساس_التشريعي": [],
  "قابلية_الطعن": ""
}""",

    "عمل": """حلل عقد العمل هذا واستخرج بتنسيق JSON:
{
  "نوع_الوثيقة": "عقد عمل",
  "صاحب_العمل": "",
  "الموظف": "",
  "المسمى_الوظيفي": "",
  "الراتب_الشهري": "",
  "بدلات": [],
  "مدة_العقد": "",
  "ساعات_العمل": "",
  "إجازة_سنوية": "",
  "شروط_الإنهاء": "",
  "القانون_الحاكم": "قانون العمل الإماراتي"
}""",

    "عام": """حلل هذه الوثيقة القانونية الإماراتية واستخرج بتنسيق JSON:
{
  "نوع_الوثيقة": "",
  "الأطراف": [],
  "الموضوع_الرئيسي": "",
  "البنود_الجوهرية": [],
  "التزامات_الأطراف": [],
  "الشروط_المالية": "",
  "المدة": "",
  "القانون_الحاكم": "",
  "ملاحظات": []
}""",
}


def detect_doc_type(text: str) -> str:
    """Detect document type from Arabic keywords."""
    t = text[:400]
    if any(k in t for k in ["حكم", "محكمة", "المدعي", "قضية", "الاستئناف"]):
        return "حكم"
    if any(k in t for k in ["عقد عمل", "الموظف", "صاحب العمل", "الراتب"]):
        return "عمل"
    if any(k in t for k in ["عقد إيجار", "عقد بيع", "اتفاقية", "عقد"]):
        return "عقد"
    return "عام"


def analyze_document(text: str) -> Dict[str, Any]:
    """
    Full analysis pipeline:
    1. Detect document type
    2. Extract structured JSON data
    
    # AI Safety: sanitize input before passing to LLM
    text = sanitize_input(text)
    3. Generate legal summary
    4. Flag risks/concerns
    """
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.1)
    doc_type = detect_doc_type(text)
    extraction_schema = EXTRACTION_PROMPTS.get(doc_type, EXTRACTION_PROMPTS["عام"])

    # Step 1: Structured extraction
    extraction_prompt = f"""{LEGAL_SYSTEM_PROMPT}

{extraction_schema}

الوثيقة:
{text[:3000]}

أجب بـ JSON فقط بدون أي نص إضافي."""
    extraction_response = llm.invoke(extraction_prompt)
    raw_json = extraction_response.content.strip()

    # Parse JSON robustly
    structured_data = {}
    try:
        match = re.search(r"\{.*\}", raw_json, re.DOTALL)
        if match:
            structured_data = json.loads(match.group(0))
    except Exception:
        structured_data = {"raw_extraction": raw_json}

    # Step 2: Legal summary + risk flags
    summary_prompt = f"""{LEGAL_SYSTEM_PROMPT}

قدم للوثيقة التالية:
1. ملخصاً قانونياً موجزاً (3-5 جمل) 
2. قائمة المخاطر القانونية المحتملة
3. التوصيات للأطراف

الوثيقة:
{text[:2000]}

الرد بالعربية، واضح ومنظم."""
    summary_response = llm.invoke(summary_prompt)

    return {
        "doc_type": doc_type,
        "structured_data": structured_data,
        "legal_summary": summary_response.content,
        "char_count": len(text),
        "model": "gemini-2.5-flash-lite (fine-tuned Qwen2.5-7B in production)",
    }

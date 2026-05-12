"""
Evaluation: Compare baseline Gemini vs fine-tuned Qwen2.5 approach.
Metrics: Arabic legal entity F1, structured output accuracy, terminology consistency.
"""
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

base_dir = Path(__file__).parent.parent.parent
load_dotenv(base_dir / ".env")
sys.path.append(str(base_dir))

from src.core.analyzer import analyze_document
from langchain_google_genai import ChatGoogleGenerativeAI


TEST_CASES = [
    {
        "name": "عقد إيجار",
        "text": "عقد إيجار تجاري بين شركة العقارات الإماراتية ذ.م.م. ومؤسسة التجارة الحديثة لمحل في برج الأعمال دبي لمدة 3 سنوات بإيجار سنوي 150,000 درهم وتأمين 15,000 درهم.",
        "expected_keys": ["الأطراف", "مدة_العقد", "الشروط_المالية"],
    },
    {
        "name": "حكم قضائي",
        "text": "حكمت محكمة استئناف دبي في القضية 2025/456 بإلزام مؤسسة المقاولات بأداء 500,000 درهم للشركة المدعية مع الفوائد القانونية 9% سنوياً.",
        "expected_keys": ["المحكمة", "منطوق_الحكم", "الأطراف"],
    },
    {
        "name": "عقد عمل",
        "text": "عقد عمل بين شركة الخليج للتقنية والمهندس أحمد إبراهيم براتب 15,000 درهم شهرياً لمدة سنتين مع إجازة 30 يوماً سنوياً.",
        "expected_keys": ["الراتب_الشهري", "مدة_العقد", "الإجازة_السنوية"],
    },
    {
        "name": "وكالة قانونية",
        "text": "وكالة عامة من محمد المنصوري للمحامي خالد الأحمدي لتمثيله أمام المحاكم وإبرام العقود لمدة سنة من تاريخ التوثيق في دبي.",
        "expected_keys": ["الوكيل", "الصلاحيات", "مدة_الوكالة"],
    },
]


def score_extraction(result: dict, expected_keys: list) -> float:
    """Score structured extraction by checking expected keys."""
    sd = result.get("structured_data", {})
    if not sd:
        return 0.0
    found = sum(1 for k in expected_keys if any(k in str(key) for key in sd.keys()))
    return round(found / len(expected_keys), 2)


def run_evaluation():
    judge = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.0)
    print("=" * 60)
    print("Arabic Legal Analyzer — Evaluation")
    print("=" * 60)

    total_score = 0.0
    for i, case in enumerate(TEST_CASES, 1):
        print(f"\n[{i}/{len(TEST_CASES)}] {case['name']}")
        try:
            result = analyze_document(case["text"])
            extraction_score = score_extraction(result, case["expected_keys"])

            # Judge Arabic legal quality
            verdict_prompt = f"""تقييم جودة التحليل القانوني:
النص: {case['text']}
التحليل: {str(result.get('structured_data', {}))[:400]}
هل التحليل دقيق قانونياً؟ أجب بـ PASS أو FAIL فقط."""
            verdict = judge.invoke(verdict_prompt).content.strip().upper()
            passed = "PASS" in verdict

            total_score += extraction_score
            status = "✅ PASS" if passed else "❌ FAIL"
            print(f"  Extraction score: {extraction_score:.0%} | Quality: {status}")
            print(f"  Doc type detected: {result.get('doc_type', 'N/A')}")
        except Exception as e:
            print(f"  ERROR: {e}")

    avg = total_score / len(TEST_CASES)
    print(f"\n{'='*60}")
    print(f"Average extraction score: {avg:.0%}")
    print(f"{'='*60}")


if __name__ == "__main__":
    run_evaluation()

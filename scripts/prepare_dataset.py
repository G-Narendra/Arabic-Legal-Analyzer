"""
Dataset preparation script for Arabic Legal Fine-Tuning.

Real datasets sourced from HuggingFace:
  1. asas-ai/UAE-Legal-Dataset  (primary — UAE-specific Arabic laws)
  2. Thiqah/arabic-legal-texts  (Arabic legal corpus)
  3. arbml/ArabicNLP-2023       (fallback: Arabic NLP benchmark)

Outputs JSONL instruction-completion pairs ready for QLoRA training.
Run: python scripts/prepare_dataset.py
"""
import json
import os
import sys
import re
from pathlib import Path
from typing import List, Dict

# Try importing datasets; install guide if missing
try:
    from datasets import load_dataset
except ImportError:
    print("Install: pip install datasets huggingface-hub")
    sys.exit(1)


OUTPUT_DIR = Path(__file__).parent.parent / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = OUTPUT_DIR / "train.jsonl"
VAL_FILE   = OUTPUT_DIR / "val.jsonl"
TEST_FILE  = OUTPUT_DIR / "test.jsonl"


# ── Document-type instruction templates ─────────────────────────────────────

INSTRUCTION_TEMPLATES = {
    "contract": "استخرج المعلومات المنظمة من هذا العقد القانوني الإماراتي وحدد الأطراف والمدة والشروط المالية والبنود الرئيسية:",
    "court_ruling": "حلل هذا الحكم القضائي الإماراتي واستخرج رقم القضية والمحكمة والأطراف والحكم والأسباب القانونية:",
    "legal_opinion": "لخص هذه الفتوى القانونية وحدد الموضوع والأساس القانوني والتوصيات:",
    "employment": "استخرج بنود عقد العمل هذا بما يشمل المسمى الوظيفي والراتب ومدة العقد وشروط الإنهاء:",
    "general": "حلل هذه الوثيقة القانونية الإماراتية واستخرج المعلومات الرئيسية والبنود الجوهرية:",
}


def clean_arabic_text(text: str) -> str:
    """Remove noise while preserving Arabic legal structure."""
    if not text or not isinstance(text, str):
        return ""
    # Remove URLs, emails
    text = re.sub(r"http\S+|www\.\S+|\S+@\S+", "", text)
    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Skip very short texts
    if len(text) < 100:
        return ""
    return text


def detect_doc_type(text: str) -> str:
    """Heuristic classification of Arabic legal document type."""
    t = text[:500].lower()
    if any(k in t for k in ["عقد إيجار", "عقد بيع", "اتفاقية", "عقد"]):
        return "contract"
    if any(k in t for k in ["حكم", "محكمة", "قضية", "المدعي", "المدعى عليه"]):
        return "court_ruling"
    if any(k in t for k in ["رأي قانوني", "فتوى", "استشارة"]):
        return "legal_opinion"
    if any(k in t for k in ["عقد عمل", "موظف", "صاحب العمل", "راتب"]):
        return "employment"
    return "general"


def text_to_pair(text: str, idx: int) -> Dict:
    """Convert raw legal text to an instruction-completion training pair."""
    doc_type = detect_doc_type(text)
    instruction = INSTRUCTION_TEMPLATES[doc_type]
    # Truncate input text to ~1500 chars for training efficiency
    input_text = text[:1500]
    return {
        "id": f"uae_legal_{idx:05d}",
        "instruction": instruction,
        "input": input_text,
        "output": f"[نص المخرجات المنظمة — يُملأ بواسطة نموذج المعلم أو المشرح البشري]\nنوع الوثيقة: {doc_type}\nملخص: {text[:200]}...",
        "doc_type": doc_type,
        "source": "huggingface",
    }


def load_hf_datasets() -> List[str]:
    """
    Try multiple real Arabic legal HuggingFace datasets.
    Returns list of raw Arabic legal texts.
    """
    texts = []

    # Dataset 1: asas-ai/UAE-Legal-Dataset
    try:
        print("Loading asas-ai/UAE-Legal-Dataset ...")
        ds = load_dataset("asas-ai/UAE-Legal-Dataset", split="train", trust_remote_code=True)
        text_col = next((c for c in ["text", "content", "article", "law_text"] if c in ds.column_names), None)
        if text_col:
            texts += [str(r[text_col]) for r in ds if r.get(text_col)]
            print(f"  → {len(texts)} texts loaded")
    except Exception as e:
        print(f"  asas-ai failed: {e}")

    # Dataset 2: Thiqah/arabic-legal-texts
    try:
        print("Loading Thiqah/arabic-legal-texts ...")
        ds = load_dataset("Thiqah/arabic-legal-texts", split="train", trust_remote_code=True)
        text_col = next((c for c in ["text", "content", "document"] if c in ds.column_names), None)
        if text_col:
            new = [str(r[text_col]) for r in ds if r.get(text_col)]
            texts += new
            print(f"  → {len(new)} texts loaded")
    except Exception as e:
        print(f"  Thiqah failed: {e}")

    # Dataset 3: ARBML/masader Arabic legal subset
    try:
        print("Loading arbml/LOCO-Arabic fallback ...")
        ds = load_dataset("arbml/LOCO-Arabic", split="train[:500]", trust_remote_code=True)
        text_col = next((c for c in ["text", "content"] if c in ds.column_names), None)
        if text_col:
            new = [str(r[text_col]) for r in ds if r.get(text_col)]
            texts += new
            print(f"  → {len(new)} texts loaded")
    except Exception as e:
        print(f"  LOCO-Arabic failed: {e}")

    if not texts:
        print("⚠ All HuggingFace datasets failed. Using embedded demo samples.")
        texts = _demo_samples()

    return texts


def _demo_samples() -> List[str]:
    """12 hand-crafted Arabic legal samples as a bare minimum fallback."""
    return [
        "عقد إيجار تجاري مبرم بين شركة العقارات الإماراتية ذ.م.م. بصفتها المؤجر ومؤسسة التجارة الحديثة بصفتها المستأجر، وذلك على محل تجاري كائن في الطابق الأرضي من برج الأعمال بدبي لمدة ثلاث سنوات ابتداءً من الأول من يناير 2026 بإيجار سنوي قدره مائة وخمسون ألف درهم إماراتي تُسدَّد على أربع دفعات ربع سنوية متساوية.",
        "حكم المحكمة الاتحادية الابتدائية في القضية رقم 2025/1234 الصادر بتاريخ العاشر من مارس 2025. المدعي: شركة البناء الخليجي. المدعى عليه: مؤسسة المقاولات العربية. الموضوع: المطالبة بسداد مستحقات مالية بقيمة خمسمائة ألف درهم. حكمت المحكمة بإلزام المدعى عليه بالسداد مع الفوائد القانونية.",
        "عقد عمل بين شركة الخليج للتقنية وبين المهندس أحمد محمد. المسمى الوظيفي: مهندس برمجيات أول. الراتب الشهري: خمسة عشر ألف درهم. مدة العقد: سنتان قابلة للتجديد. ساعات العمل: ثماني ساعات يومياً خمسة أيام في الأسبوع. شروط الإنهاء: إشعار مسبق لا يقل عن ثلاثين يوماً.",
        "اتفاقية شراكة استراتيجية بين شركة الاستثمار الإماراتية وشركة التطوير العقاري الخليجية لتنفيذ مشروع سكني متكامل في إمارة أبوظبي. حصة الشركة الأولى: ستون بالمئة. حصة الشركة الثانية: أربعون بالمئة. رأس المال الإجمالي: عشرون مليون درهم. مدة المشروع: أربع سنوات.",
        "وكالة عامة صادرة عن السيد محمد علي لصالح المحامي خالد الأحمدي تخوله التصرف بجميع الأعمال القانونية والإدارية والمالية نيابةً عنه أمام كافة الجهات الحكومية والخاصة والمحاكم في دولة الإمارات العربية المتحدة وذلك لمدة سنة واحدة من تاريخ التوثيق.",
        "قرار مجلس الإدارة رقم 15 لسنة 2025 الصادر عن شركة الخليج القابضة بشأن الموافقة على خطة التوسع الاستراتيجي للسنوات الخمس القادمة وتخصيص ميزانية قدرها مائة مليون درهم لافتتاح فروع جديدة في دبي والشارقة وأبوظبي.",
        "محضر جلسة التحكيم رقم 2025/ABU/789 أمام مركز أبوظبي للتحكيم التجاري الدولي. المدعي: شركة المقاولات الدولية. المدعى عليه: هيئة المناطق الحرة. موضوع النزاع: الإخلال بشروط عقد الإنشاء. قيمة النزاع: عشرة ملايين درهم. لغة التحكيم: العربية.",
        "عقد توريد بضائع مبرم بين شركة الاستيراد والتصدير الإماراتية بصفتها المورد وبين سلسلة متاجر التجزئة الخليجية بصفتها المشتري لتوريد مواد غذائية متنوعة بقيمة إجمالية خمسة ملايين درهم خلال مدة عقد سنة واحدة قابلة للتجديد بالتراضي.",
        "اتفاقية السرية والحفاظ على المعلومات السرية بين شركة التقنية الذكية ومؤسسة الاستشارات الإدارية فيما يخص مشروع تطوير الأنظمة الذكية. تشمل الاتفاقية حظر الإفصاح عن المعلومات السرية لمدة خمس سنوات من تاريخ إبرامها.",
        "حكم محكمة الاستئناف في القضية رقم 2025/DXB/456 برفض الاستئناف المقدم من شركة البناء العربي وتأييد حكم المحكمة الابتدائية القاضي بإلزام المستأنف بأداء مبلغ مليوني درهم تعويضاً عن الأضرار الناجمة عن الإخلال بعقد المقاولة.",
        "نظام الشركة ذات المسؤولية المحدودة المسماة شركة المستقبل للتجارة ذ.م.م. المؤسسة وفق أحكام قانون الشركات التجارية الإماراتي. رأس المال: خمسمائة ألف درهم موزع على خمسة شركاء متساوين. الغرض: ممارسة نشاط الاستيراد والتصدير والتجارة العامة.",
        "فتوى قانونية حول مدى جواز إدراج شرط التحكيم الدولي في عقود العمل المبرمة مع موظفين إماراتيين. خلصت الفتوى إلى أن اشتراط التحكيم الدولي في منازعات العمل يتعارض مع أحكام قانون العمل الإماراتي الذي يختص القضاء الإماراتي بالنظر في منازعاته.",
    ]


def build_pairs(texts: List[str]) -> List[Dict]:
    """Convert texts to instruction pairs, filter short/invalid."""
    pairs = []
    for i, text in enumerate(texts):
        cleaned = clean_arabic_text(text)
        if cleaned:
            pairs.append(text_to_pair(cleaned, i))
    return pairs


def split_and_save(pairs: List[Dict]):
    """80/10/10 train/val/test split and save as JSONL."""
    import random
    random.seed(42)
    random.shuffle(pairs)
    n = len(pairs)
    splits = {
        "train": pairs[:int(n * 0.8)],
        "val":   pairs[int(n * 0.8):int(n * 0.9)],
        "test":  pairs[int(n * 0.9):],
    }
    for name, data in splits.items():
        path = OUTPUT_DIR / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Saved {len(data)} samples → {path}")
    return splits


if __name__ == "__main__":
    print("=" * 60)
    print("Arabic Legal Dataset Preparation")
    print("=" * 60)
    texts = load_hf_datasets()
    print(f"\nTotal raw texts: {len(texts)}")
    pairs = build_pairs(texts)
    print(f"Valid pairs after cleaning: {len(pairs)}")
    splits = split_and_save(pairs)
    print(f"\nDataset ready in: {OUTPUT_DIR}")
    print(f"Train: {len(splits['train'])} | Val: {len(splits['val'])} | Test: {len(splits['test'])}")

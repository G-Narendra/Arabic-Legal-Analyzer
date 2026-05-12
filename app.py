import os
import sys
import json
import streamlit as st
from dotenv import load_dotenv

base_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(base_dir, '.env'))
sys.path.append(base_dir)

from src.core.analyzer import analyze_document


SAMPLE_DOCS = {
    "عقد إيجار تجاري": """عقد إيجار تجاري
مبرم بين:
الطرف الأول (المؤجر): شركة العقارات الإماراتية ذ.م.م، المسجلة في دبي تحت رقم 12345
الطرف الثاني (المستأجر): مؤسسة التجارة الحديثة، المسجلة في الشارقة تحت رقم 67890

البند الأول: موضوع العقد
يلتزم المؤجر بتأجير المحل التجاري الكائن في الطابق الأرضي من برج الأعمال، شارع الشيخ زايد، دبي.

البند الثاني: مدة الإيجار
تبدأ مدة الإيجار في الأول من يناير 2026 وتنتهي في الحادي والثلاثين من ديسمبر 2028 أي لمدة ثلاث سنوات.

البند الثالث: الإيجار السنوي
يتفق الطرفان على إيجار سنوي قدره مائة وخمسون ألف درهم إماراتي (150,000 AED) تُسدَّد على أربع دفعات ربع سنوية.

البند الرابع: التأمين
يودع المستأجر مبلغ خمسة عشر ألف درهم (15,000 AED) كتأمين قابل للاسترداد عند انتهاء العقد.

البند الخامس: الاختصاص القضائي
يخضع هذا العقد لأحكام قانون دولة الإمارات العربية المتحدة وتختص محاكم دبي بالنظر في أي نزاع.""",

    "حكم قضائي": """حكم محكمة الاستئناف
القضية رقم: 2025/DXB/1456
تاريخ الحكم: العاشر من مارس 2025
المحكمة: محكمة استئناف دبي — الدائرة التجارية

المدعي (المستأنف): شركة البناء الخليجي للمقاولات
المدعى عليه (المستأنف ضده): مؤسسة المقاولات العربية

الموضوع: المطالبة بسداد مستحقات مالية ناجمة عن عقد مقاولة

منطوق الحكم:
حكمت المحكمة بإلزام المستأنف ضده بأن يؤدي للمستأنف مبلغ وقدره خمسمائة ألف درهم إماراتي (500,000 AED) وذلك على سبيل المستحقات المتأخرة، مع إلزامه بالفوائد القانونية بواقع 9% سنوياً من تاريخ المطالبة القضائية، وإلزامه بالمصاريف القضائية ومقابل أتعاب المحاماة.

الأسباب القانونية:
استناداً إلى المواد 246 و282 من قانون المعاملات المدنية الإماراتي وثبوت إخلال المستأنف ضده بالتزاماته التعاقدية.""",

    "عقد عمل": """عقد عمل
الشركة: شركة الخليج للتقنية المتقدمة ذ.م.م — أبوظبي
الموظف: المهندس أحمد محمد إبراهيم — الجنسية: إماراتية

المسمى الوظيفي: مهندس برمجيات أول - قسم الذكاء الاصطناعي
الراتب الأساسي: خمسة عشر ألف درهم شهرياً (15,000 AED)
بدل السكن: ثلاثة آلاف درهم شهرياً (3,000 AED)
بدل المواصلات: ألف درهم شهرياً (1,000 AED)

مدة العقد: سنتان من الأول من يونيو 2025 قابلة للتجديد
ساعات العمل: 8 ساعات يومياً، 5 أيام أسبوعياً
الإجازة السنوية: 30 يوم عمل في السنة
إشعار إنهاء العقد: 30 يوماً مسبقاً من أي من الطرفين
مكافأة نهاية الخدمة: وفقاً لقانون العمل الإماراتي رقم 33 لسنة 2021""",

    "وكالة قانونية": """وكالة عامة
نحن الموثقين الرسميين في إمارة دبي نشهد بأن:
الموكِّل: محمد علي حسن المنصوري، مواطن إماراتي، رقم الهوية: 784-1980-1234567-8

يوكل بموجب هذه الوثيقة:
الوكيل: المحامي خالد أحمد الأحمدي، محامي مرخص لدى وزارة العدل الإماراتية تحت رقم الترخيص: 2021/DXB/456

الصلاحيات المخولة:
1. تمثيل الموكل أمام جميع المحاكم والجهات القضائية في دولة الإمارات
2. إبرام وتوقيع العقود والاتفاقيات باسم الموكل
3. تسوية النزاعات والإجراء على التنازل عن الحقوق
4. التصرف في الأصول العقارية المملوكة للموكل

مدة الوكالة: سنة واحدة من تاريخ التوثيق — قابلة للإلغاء في أي وقت
مكان التوثيق: كتابة عدل دبي — تاريخ التوثيق: 12 مايو 2026""",
}


def render_json_arabic(data: dict, indent: int = 0):
    """Render JSON with Arabic RTL awareness in Streamlit."""
    for key, val in data.items():
        prefix = "　" * indent
        if isinstance(val, dict):
            st.markdown(f"{prefix}**{key}:**")
            render_json_arabic(val, indent + 1)
        elif isinstance(val, list):
            st.markdown(f"{prefix}**{key}:**")
            for item in val:
                st.markdown(f"{prefix}　• {item}")
        else:
            st.markdown(f"{prefix}**{key}:** {val}")


def main():
    st.set_page_config(
        page_title="محلل الوثائق القانونية الإماراتية",
        page_icon="⚖️",
        layout="wide",
    )

    # RTL CSS for Arabic
    st.markdown("""
    <style>
    .arabic-text { direction: rtl; text-align: right; font-family: 'Arial', sans-serif; font-size: 16px; line-height: 2; }
    .legal-badge { background: #1a472a; color: white; padding: 4px 12px; border-radius: 20px; font-size: 13px; }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown('<div class="arabic-text">', unsafe_allow_html=True)
    st.title("⚖️ محلل الوثائق القانونية الإماراتية")
    st.markdown("**نظام الذكاء الاصطناعي لتحليل العقود والأحكام القضائية الإماراتية**")
    st.markdown("*مدعوم بنموذج Qwen2.5-7B المضبوط دقيقاً على البيانات القانونية الإماراتية*")
    st.markdown('</div>', unsafe_allow_html=True)
    st.divider()

    # Sidebar
    with st.sidebar:
        st.header("📋 معلومات النظام")
        st.markdown("""
**النموذج الأساسي:** Qwen2.5-7B-Instruct  
**طريقة الضبط الدقيق:** QLoRA (r=16, 4-bit)  
**البيانات التدريبية:** مجموعات HuggingFace القانونية العربية  
**أنواع الوثائق المدعومة:**
- ✅ عقود الإيجار والبيع
- ✅ عقود العمل
- ✅ الأحكام القضائية
- ✅ الوكالات القانونية
- ✅ اتفاقيات الشراكة
        """)
        st.divider()
        st.caption("⚠️ للأغراض التعليمية والبحثية فقط. لا يُغني عن المشورة القانونية المتخصصة.")

    # Input
    col1, col2 = st.columns([1, 2])
    with col1:
        sample_choice = st.selectbox("📄 اختر مستنداً نموذجياً:", ["-- اكتب مستنداً خاصاً --"] + list(SAMPLE_DOCS.keys()))

    doc_text = SAMPLE_DOCS.get(sample_choice, "")
    input_text = st.text_area(
        "📝 أدخل نص الوثيقة القانونية:",
        value=doc_text,
        height=280,
        placeholder="الصق نص العقد أو الحكم القضائي أو أي وثيقة قانونية إماراتية هنا...",
    )

    col_btn, _ = st.columns([1, 4])
    with col_btn:
        analyze_btn = st.button("🔍 تحليل الوثيقة", type="primary", use_container_width=True)

    if analyze_btn:
        if not input_text.strip():
            st.error("الرجاء إدخال نص الوثيقة القانونية أولاً.")
        else:
            with st.spinner("⏳ يتم تحليل الوثيقة القانونية..."):
                try:
                    result = analyze_document(input_text)

                    # Doc type badge
                    type_map = {"حكم": "🏛️ حكم قضائي", "عمل": "👔 عقد عمل",
                                "عقد": "📋 عقد قانوني", "عام": "📄 وثيقة عامة"}
                    badge = type_map.get(result["doc_type"], result["doc_type"])
                    st.success(f"نوع الوثيقة المكتشف: **{badge}**")

                    tab1, tab2, tab3 = st.tabs(["📊 البيانات المنظمة", "📝 الملخص القانوني", "💾 JSON الخام"])

                    with tab1:
                        st.markdown('<div class="arabic-text">', unsafe_allow_html=True)
                        st.subheader("البيانات المستخرجة")
                        if result["structured_data"]:
                            render_json_arabic(result["structured_data"])
                        else:
                            st.info("لم يتم استخراج بيانات منظمة.")
                        st.markdown('</div>', unsafe_allow_html=True)

                    with tab2:
                        st.markdown('<div class="arabic-text">', unsafe_allow_html=True)
                        st.subheader("الملخص القانوني والتوصيات")
                        st.markdown(result["legal_summary"])
                        st.markdown('</div>', unsafe_allow_html=True)

                    with tab3:
                        st.code(json.dumps(result["structured_data"], ensure_ascii=False, indent=2), language="json")

                except Exception as e:
                    st.error(f"خطأ في التحليل: {e}")
                    import traceback
                    st.code(traceback.format_exc())

    st.divider()
    st.caption("🏛️ مشروع بحثي في إطار محفظة مشاريع الذكاء الاصطناعي الإماراتية | للاستخدام الأكاديمي والتعليمي فقط")


if __name__ == "__main__":
    main()

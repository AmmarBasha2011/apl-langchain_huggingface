"""مولّد تلقائياً — مكتبة langchain_huggingface لـ APL.

مكتبة langchain_huggingface للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية langchain_huggingface، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

LANGCHAIN_HUGGINGFACE_FUNCS = {
    "لانجتشين_هوجينجفاك_تشات_موديلس_هوجينجفاك_TGI_ريسبونس": "langchain_huggingface.chat_models.huggingface.TGI_RESPONSE",
    "لانجتشين_هوجينجفاك_تشات_موديلس_هوجينجفاك_TGI_ميساج": "langchain_huggingface.chat_models.huggingface.TGI_MESSAGE",
    "لانجتشين_هوجينجفاك_تشات_موديلس_هوجينجفاك_تشات_هوجينج_فاك": "langchain_huggingface.chat_models.huggingface.ChatHuggingFace",
    "لانجتشين_هوجينجفاك_تشات_موديلس_هوجينجفاك_تشات_هوجينج_فاك_بيند_تولس": "langchain_huggingface.chat_models.huggingface.ChatHuggingFace.bind_tools",
    "لانجتشين_هوجينجفاك_تشات_موديلس_هوجينجفاك_تشات_هوجينج_فاك_فاليدات_لم": "langchain_huggingface.chat_models.huggingface.ChatHuggingFace.validate_llm",
    "لانجتشين_هوجينجفاك_تشات_موديلس_هوجينجفاك_تشات_هوجينج_فاك_فروم_موديل_يد": "langchain_huggingface.chat_models.huggingface.ChatHuggingFace.from_model_id",
    "لانجتشين_هوجينجفاك_تشات_موديلس_هوجينجفاك_تشات_هوجينج_فاك_ويث_ستروكتوريد_اوتبوت": "langchain_huggingface.chat_models.huggingface.ChatHuggingFace.with_structured_output",
    "لانجتشين_هوجينجفاك_لمس_هوجينجفاك_بيبيلين_هوجينج_فاك_بيبيلين": "langchain_huggingface.llms.huggingface_pipeline.HuggingFacePipeline",
    "لانجتشين_هوجينجفاك_لمس_هوجينجفاك_بيبيلين_هوجينج_فاك_بيبيلين_بر_ينيت_فاليداتور": "langchain_huggingface.llms.huggingface_pipeline.HuggingFacePipeline.pre_init_validator",
    "لانجتشين_هوجينجفاك_لمس_هوجينجفاك_بيبيلين_هوجينج_فاك_بيبيلين_فروم_موديل_يد": "langchain_huggingface.llms.huggingface_pipeline.HuggingFacePipeline.from_model_id",
    "لانجتشين_هوجينجفاك_لمس_هوجينجفاك_يندبوينت_هوجينج_فاك_يندبوينت": "langchain_huggingface.llms.huggingface_endpoint.HuggingFaceEndpoint",
    "لانجتشين_هوجينجفاك_لمس_هوجينجفاك_يندبوينت_هوجينج_فاك_يندبوينت_بويلد_يكسترا": "langchain_huggingface.llms.huggingface_endpoint.HuggingFaceEndpoint.build_extra",
    "لانجتشين_هوجينجفاك_لمس_هوجينجفاك_يندبوينت_هوجينج_فاك_يندبوينت_فاليدات_ينفيرونمينت": "langchain_huggingface.llms.huggingface_endpoint.HuggingFaceEndpoint.validate_environment",
    "لانجتشين_هوجينجفاك_يمبيدينجس_هوجينجفاك_هوجينج_فاك_يمبيدينجس": "langchain_huggingface.embeddings.huggingface.HuggingFaceEmbeddings",
    "لانجتشين_هوجينجفاك_يمبيدينجس_هوجينجفاك_هوجينج_فاك_يمبيدينجس_يمبيد_دوكومينتس": "langchain_huggingface.embeddings.huggingface.HuggingFaceEmbeddings.embed_documents",
    "لانجتشين_هوجينجفاك_يمبيدينجس_هوجينجفاك_هوجينج_فاك_يمبيدينجس_يمبيد_كويري": "langchain_huggingface.embeddings.huggingface.HuggingFaceEmbeddings.embed_query",
    "لانجتشين_هوجينجفاك_يمبيدينجس_هوجينجفاك_يندبوينت_هوجينج_فاك_يندبوينت_يمبيدينجس": "langchain_huggingface.embeddings.huggingface_endpoint.HuggingFaceEndpointEmbeddings",
    "لانجتشين_هوجينجفاك_يمبيدينجس_هوجينجفاك_يندبوينت_هوجينج_فاك_يندبوينت_يمبيدينجس_ايمبيد_دوكومينتس": "langchain_huggingface.embeddings.huggingface_endpoint.HuggingFaceEndpointEmbeddings.aembed_documents",
    "لانجتشين_هوجينجفاك_يمبيدينجس_هوجينجفاك_يندبوينت_هوجينج_فاك_يندبوينت_يمبيدينجس_ايمبيد_كويري": "langchain_huggingface.embeddings.huggingface_endpoint.HuggingFaceEndpointEmbeddings.aembed_query",
    "لانجتشين_هوجينجفاك_يمبيدينجس_هوجينجفاك_يندبوينت_هوجينج_فاك_يندبوينت_يمبيدينجس_فاليدات_ينفيرونمينت": "langchain_huggingface.embeddings.huggingface_endpoint.HuggingFaceEndpointEmbeddings.validate_environment",
    "لانجتشين_هوجينجفاك_يمبيدينجس_هوجينجفاك_يندبوينت_هوجينج_فاك_يندبوينت_يمبيدينجس_يمبيد_دوكومينتس": "langchain_huggingface.embeddings.huggingface_endpoint.HuggingFaceEndpointEmbeddings.embed_documents",
    "لانجتشين_هوجينجفاك_يمبيدينجس_هوجينجفاك_يندبوينت_هوجينج_فاك_يندبوينت_يمبيدينجس_يمبيد_كويري": "langchain_huggingface.embeddings.huggingface_endpoint.HuggingFaceEndpointEmbeddings.embed_query",
}

LANGCHAIN_HUGGINGFACE_CONSTS = {
    "لانجتشين_هوجينجفاك_تشات_موديلس_هوجينجفاك_TYPE_تشيكينج": "langchain_huggingface.chat_models.huggingface.TYPE_CHECKING",
    "لانجتشين_هوجينجفاك_لمس_هوجينجفاك_بيبيلين_افتراضي_BATCH_SIZE": "langchain_huggingface.llms.huggingface_pipeline.DEFAULT_BATCH_SIZE",
    "لانجتشين_هوجينجفاك_لمس_هوجينجفاك_بيبيلين_افتراضي_MODEL_ID": "langchain_huggingface.llms.huggingface_pipeline.DEFAULT_MODEL_ID",
    "لانجتشين_هوجينجفاك_لمس_هوجينجفاك_بيبيلين_افتراضي_TASK": "langchain_huggingface.llms.huggingface_pipeline.DEFAULT_TASK",
    "لانجتشين_هوجينجفاك_لمس_هوجينجفاك_بيبيلين_يمبورت_ERROR": "langchain_huggingface.llms.huggingface_pipeline.IMPORT_ERROR",
    "لانجتشين_هوجينجفاك_يمبيدينجس_هوجينجفاك_يندبوينت_افتراضي_MODEL": "langchain_huggingface.embeddings.huggingface_endpoint.DEFAULT_MODEL",
}

IMPORT_MODULES = ['langchain_huggingface', 'langchain_huggingface.chat_models.huggingface', 'langchain_huggingface.embeddings.huggingface', 'langchain_huggingface.embeddings.huggingface_endpoint', 'langchain_huggingface.llms.huggingface_endpoint', 'langchain_huggingface.llms.huggingface_pipeline']
IMPORT_CHECK = r"(?<![\w.])(?:langchain_huggingface)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

LANGCHAIN_HUGGINGFACE_HELP = [
    "# langchain_huggingface - مكتبة langchain_huggingface للغة APL",
]

_LANGCHAIN_HUGGINGFACE_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _langchain_huggingface_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in LANGCHAIN_HUGGINGFACE_CONSTS:
        return LANGCHAIN_HUGGINGFACE_CONSTS[word]
    if word in LANGCHAIN_HUGGINGFACE_FUNCS:
        return LANGCHAIN_HUGGINGFACE_FUNCS[word] + (open_paren or "")
    return match.group(0)


def LANGCHAIN_HUGGINGFACE_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _LANGCHAIN_HUGGINGFACE_TOKEN.sub(_langchain_huggingface_replace, text)

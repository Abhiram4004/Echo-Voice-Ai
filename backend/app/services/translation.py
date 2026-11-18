from typing import Dict, List, Optional, Any
from pathlib import Path
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from app.core.config import settings
from app.schemas.models import SupportedLanguage, LANGUAGE_NAMES

_translation_model = None
_translation_tokenizer = None
_active_engine_name = None


def get_translation_engine():
    """
    Lazy loader for neural machine translation.
    Attempts IndicTrans2 if user has granted access/token,
    otherwise uses verified open NLLB-200 model with identical FLORES-200 language codes.
    """
    global _translation_model, _translation_tokenizer, _active_engine_name
    
    if _translation_model is not None:
        return _translation_model, _translation_tokenizer, _active_engine_name

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Try IndicTrans2 if configured or if token provided
    if settings.HF_TOKEN:
        try:
            print(f"[Translation] Attempting to load IndicTrans2: {settings.INDICTRANS2_MODEL_NAME}")
            tok = AutoTokenizer.from_pretrained(
                settings.INDICTRANS2_MODEL_NAME,
                token=settings.HF_TOKEN,
                trust_remote_code=True
            )
            model = AutoModelForSeq2SeqLM.from_pretrained(
                settings.INDICTRANS2_MODEL_NAME,
                token=settings.HF_TOKEN,
                trust_remote_code=True
            ).to(device)
            _translation_model = model
            _translation_tokenizer = tok
            _active_engine_name = "IndicTrans2 (AI4Bharat)"
            print("[Translation] Successfully loaded IndicTrans2 engine!")
            return _translation_model, _translation_tokenizer, _active_engine_name
        except Exception as e:
            print(f"[Translation] IndicTrans2 not available or gated: {str(e)}. Falling back to NLLB-200.")

    # 2. Open NLLB-200 engine (Verified local inference, identical FLORES-200 codes)
    print(f"[Translation] Loading NLLB-200 engine: {settings.NLLB_MODEL_NAME} on {device}")
    tok = AutoTokenizer.from_pretrained(settings.NLLB_MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(settings.NLLB_MODEL_NAME).to(device)
    
    _translation_model = model
    _translation_tokenizer = tok
    _active_engine_name = "NLLB-200 (Meta AI / FLORES-200)"
    print("[Translation] Successfully loaded NLLB-200 engine!")
    
    return _translation_model, _translation_tokenizer, _active_engine_name


def translate_text(
    english_text: str,
    target_languages: List[SupportedLanguage]
) -> Dict[SupportedLanguage, str]:
    """
    Translates English input text into requested Indic languages.
    Returns:
        dict mapping SupportedLanguage enum to native-script translated text.
    """
    if not english_text or not english_text.strip():
        return {lang: "" for lang in target_languages}
        
    model, tokenizer, engine_name = get_translation_engine()
    device = next(model.parameters()).device
    
    translations: Dict[SupportedLanguage, str] = {}
    
    for tgt_lang in target_languages:
        try:
            lang_code = tgt_lang.value
            inputs = tokenizer(english_text, return_tensors="pt").to(device)
            
            forced_bos_token_id = tokenizer.convert_tokens_to_ids(lang_code)
            with torch.no_grad():
                generated_tokens = model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos_token_id,
                    max_length=256,
                    num_beams=4,
                    early_stopping=True
                )
                
            translated = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()
            translations[tgt_lang] = translated
        except Exception as e:
            print(f"[Translation Error] Failed translating to {tgt_lang}: {str(e)}")
            translations[tgt_lang] = f"[Translation Error: {str(e)}]"
            
    return translations


class TranslationService:
    @property
    def active_engine(self):
        return _active_engine_name

    def translate(self, text: str, target_language: SupportedLanguage) -> Dict[str, Any]:
        result = translate_text(text, [target_language])
        translated = result.get(target_language, "")
        return {
            "source_text": text,
            "target_language": target_language.value,
            "translated_text": translated,
            "engine": _active_engine_name or "NLLB-200"
        }

    def translate_multi(self, text: str, target_languages: List[SupportedLanguage]) -> Dict[SupportedLanguage, str]:
        return translate_text(text, target_languages)


translation_service = TranslationService()

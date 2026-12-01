from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from app.core.config import settings
from app.schemas.models import (
    SupportedLanguage,
    LANGUAGE_NAMES,
    resolve_language
)

_translation_model = None
_translation_tokenizer = None
_active_engine_name = None


def get_translation_engine():
    """
    Lazy loader for neural machine translation.
    Uses open NLLB-200 multilingual model with native FLORES-200 codes supporting
    all directions: English->Indic, Indic->English, and Indic->Indic (Telugu, Hindi, Tamil, Malayalam).
    """
    global _translation_model, _translation_tokenizer, _active_engine_name
    
    if _translation_model is not None:
        return _translation_model, _translation_tokenizer, _active_engine_name

    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. IndicTrans2 check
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

    # 2. Multilingual NLLB-200 engine (Try local cache first for instant loading)
    print(f"[Translation] Loading Multilingual NLLB-200 engine: {settings.NLLB_MODEL_NAME} on {device}")
    try:
        tok = AutoTokenizer.from_pretrained(settings.NLLB_MODEL_NAME, local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(settings.NLLB_MODEL_NAME, local_files_only=True).to(device)
    except Exception:
        tok = AutoTokenizer.from_pretrained(settings.NLLB_MODEL_NAME)
        model = AutoModelForSeq2SeqLM.from_pretrained(settings.NLLB_MODEL_NAME).to(device)
    
    _translation_model = model
    _translation_tokenizer = tok
    _active_engine_name = "NLLB-200 (Meta AI / FLORES-200 Many-to-Many)"
    print("[Translation] Successfully loaded NLLB-200 engine!")
    
    return _translation_model, _translation_tokenizer, _active_engine_name


def translate_text(
    source_text: str,
    source_language: Union[SupportedLanguage, str],
    target_languages: List[Union[SupportedLanguage, str]]
) -> Dict[SupportedLanguage, str]:
    """
    Translates source text from ANY supported language into ANY requested target languages.
    Supports:
        - English -> Telugu, Hindi, Tamil, Malayalam
        - Telugu, Hindi, Tamil, Malayalam -> English
        - Indic -> Indic (e.g. Telugu -> Hindi + Tamil)
        - Same-language (voice-preserving re-synthesis)
        
    Returns:
        dict mapping SupportedLanguage enum to native-script translated text.
    """
    if not source_text or not source_text.strip():
        return {resolve_language(lang) or lang: "" for lang in target_languages}
        
    # Resolve source language
    src_enum = resolve_language(str(source_language)) or SupportedLanguage.ENGLISH
    src_flores = src_enum.value
    
    model, tokenizer, engine_name = get_translation_engine()
    device = next(model.parameters()).device
    
    translations: Dict[SupportedLanguage, str] = {}
    
    for tgt in target_languages:
        tgt_enum = resolve_language(str(tgt))
        if not tgt_enum:
            continue
            
        tgt_flores = tgt_enum.value
        
        # Check for same language: treat as voice-preserving re-synthesis without corrupting text
        if src_enum == tgt_enum:
            translations[tgt_enum] = source_text.strip()
            continue
            
        try:
            # Set source language on NLLB tokenizer
            tokenizer.src_lang = src_flores
            inputs = tokenizer(source_text, return_tensors="pt").to(device)
            
            forced_bos_token_id = tokenizer.convert_tokens_to_ids(tgt_flores)
            # Use num_beams=1 or 2 for fast, high-quality CPU inference
            num_beams = 2 if torch.cuda.is_available() else 1
            gen_kwargs = {
                "forced_bos_token_id": forced_bos_token_id,
                "max_new_tokens": 128,
                "num_beams": num_beams
            }
            if num_beams > 1:
                gen_kwargs["early_stopping"] = True

            with torch.no_grad():
                generated_tokens = model.generate(
                    **inputs,
                    **gen_kwargs
                )
                
            translated = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()
            translations[tgt_enum] = translated
            print(f"[Translation] {src_enum.value} -> {tgt_enum.value}: '{translated}'")
        except Exception as e:
            print(f"[Translation Error] Failed translating {src_enum.value} to {tgt_enum.value}: {str(e)}")
            raise RuntimeError(f"Translation from {src_enum.value} to {tgt_enum.value} failed: {str(e)}")
            
    return translations


class TranslationService:
    @property
    def active_engine(self):
        return _active_engine_name

    def translate(
        self,
        text: str,
        source_language: Union[SupportedLanguage, str],
        target_language: Union[SupportedLanguage, str]
    ) -> Dict[str, Any]:
        tgt_enum = resolve_language(str(target_language)) or SupportedLanguage.TELUGU
        result = translate_text(text, source_language, [tgt_enum])
        translated = result.get(tgt_enum, "")
        return {
            "source_text": text,
            "source_language": getattr(source_language, "value", str(source_language)),
            "target_language": tgt_enum.value,
            "translated_text": translated,
            "engine": _active_engine_name or "NLLB-200"
        }

    def translate_multi(
        self,
        text: str,
        source_language: Union[SupportedLanguage, str],
        target_languages: List[Union[SupportedLanguage, str]]
    ) -> Dict[SupportedLanguage, str]:
        return translate_text(text, source_language, target_languages)


translation_service = TranslationService()

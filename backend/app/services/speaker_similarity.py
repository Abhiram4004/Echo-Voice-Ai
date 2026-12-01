from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np
import torch
import librosa
from app.schemas.models import SpeakerSimilarityMetrics
from app.core.config import settings

_speaker_classifier = None


def get_speaker_classifier():
    """Lazy loader for SpeechBrain ECAPA-TDNN speaker verification model."""
    global _speaker_classifier
    if _speaker_classifier is not None:
        return _speaker_classifier
        
    try:
        torch.set_num_threads(1)
        from speechbrain.inference.speaker import EncoderClassifier
        savedir = str(settings.MODELS_DIR / "speechbrain_ecapa")
        _speaker_classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=savedir,
            run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"}
        )
        return _speaker_classifier
    except Exception as e:
        print(f"[Speaker Similarity] ECAPA-TDNN model load warning: {e}")
        return None


def compute_speaker_similarity(
    ref_audio_path: Union[str, Path],
    synth_audio_path: Union[str, Path]
) -> SpeakerSimilarityMetrics:
    """
    Computes cosine similarity between reference voice and synthesized voice embeddings.
    Adheres strictly to academic honesty: cross-language speaker embeddings
    reflect phonetic and language domain shifts in addition to speaker timbre.
    """
    classifier = get_speaker_classifier()
    
    if classifier is not None:
        try:
            # Load waveforms
            ref_sig, _ = librosa.load(str(ref_audio_path), sr=16000)
            synth_sig, _ = librosa.load(str(synth_audio_path), sr=16000)
            
            ref_tensor = torch.tensor(ref_sig).unsqueeze(0)
            synth_tensor = torch.tensor(synth_sig).unsqueeze(0)
            
            # Extract 192-dim ECAPA embeddings
            with torch.no_grad():
                emb_ref = classifier.encode_batch(ref_tensor).squeeze().cpu().numpy()
                emb_synth = classifier.encode_batch(synth_tensor).squeeze().cpu().numpy()
                
            # Cosine similarity
            norm_ref = np.linalg.norm(emb_ref)
            norm_synth = np.linalg.norm(emb_synth)
            
            if norm_ref > 0 and norm_synth > 0:
                cos_sim = float(np.dot(emb_ref, emb_synth) / (norm_ref * norm_synth))
            else:
                cos_sim = 0.0
                
            cos_sim_clamped = max(-1.0, min(1.0, cos_sim))
            
            return SpeakerSimilarityMetrics(
                cosine_similarity=round(cos_sim_clamped, 4),
                interpretation_note=(
                    "Evaluated via SpeechBrain ECAPA-TDNN 192-dim embeddings. "
                    "Notice: Cross-language embeddings reflect phonetic differences across languages "
                    "in addition to speaker timbre; similarity values are exploratory and do not "
                    "equate to a literal voice identity percentage."
                )
            )
        except Exception as e:
            print(f"[Speaker Similarity] Error calculating ECAPA similarity: {e}")

    # Fallback to MFCC timbre cosine similarity if ECAPA-TDNN is unavailable
    try:
        y_ref, _ = librosa.load(str(ref_audio_path), sr=16000)
        y_synth, _ = librosa.load(str(synth_audio_path), sr=16000)
        
        mfcc_ref = np.mean(librosa.feature.mfcc(y=y_ref, sr=16000, n_mfcc=20), axis=1)
        mfcc_synth = np.mean(librosa.feature.mfcc(y=y_synth, sr=16000, n_mfcc=20), axis=1)
        
        cos_sim = float(np.dot(mfcc_ref, mfcc_synth) / (np.linalg.norm(mfcc_ref) * np.linalg.norm(mfcc_synth) + 1e-8))
        return SpeakerSimilarityMetrics(
            cosine_similarity=round(float(np.clip(cos_sim, -1.0, 1.0)), 4),
            interpretation_note="Exploratory MFCC spectral-envelope similarity. Cross-language comparisons vary with phonetics."
        )
    except Exception:
        return SpeakerSimilarityMetrics(
            cosine_similarity=0.0,
            interpretation_note="Acoustic similarity could not be extracted for this sample."
        )


class SpeakerSimilarityService:
    @property
    def encoder(self):
        return _speaker_classifier

    def extract_embedding(self, audio_path: Union[str, Path]) -> Optional[np.ndarray]:
        classifier = get_speaker_classifier()
        if classifier is None:
            return None
        try:
            sig, _ = librosa.load(str(audio_path), sr=16000)
            tensor = torch.tensor(sig).unsqueeze(0)
            with torch.no_grad():
                emb = classifier.encode_batch(tensor).squeeze().cpu().numpy()
            return emb
        except Exception:
            return None

    def compare_speakers(self, reference_audio: Union[str, Path], target_audio: Union[str, Path]) -> SpeakerSimilarityMetrics:
        return compute_speaker_similarity(reference_audio, target_audio)


speaker_similarity_service = SpeakerSimilarityService()

export const SUPPORTED_LANGUAGES = [
  {
    id: "tel_Telu",
    name: "Telugu",
    nativeName: "తెలుగు",
    code: "te",
    isPrimary: true,
    description: "Primary Indic Target Language"
  },
  {
    id: "hin_Deva",
    name: "Hindi",
    nativeName: "हिन्दी",
    code: "hi",
    isPrimary: false,
    description: "Devanagari Script"
  },
  {
    id: "tam_Taml",
    name: "Tamil",
    nativeName: "தமிழ்",
    code: "ta",
    isPrimary: false,
    description: "Tamil Script"
  },
  {
    id: "mal_Mlym",
    name: "Malayalam",
    nativeName: "മലയാളം",
    code: "ml",
    isPrimary: false,
    description: "Malayalam Script"
  },
  {
    id: "eng_Latn",
    name: "English",
    nativeName: "English",
    code: "en",
    isPrimary: false,
    description: "Voice-Conditioned English Output"
  }
];

export const SOURCE_LANGUAGES = [
  { id: "auto", name: "Auto Detect (AI)", nativeName: "Auto", code: "auto" },
  { id: "tel_Telu", name: "Telugu", nativeName: "తెలుగు", code: "te" },
  { id: "hin_Deva", name: "Hindi", nativeName: "हिन्दी", code: "hi" },
  { id: "tam_Taml", name: "Tamil", nativeName: "தமிழ்", code: "ta" },
  { id: "mal_Mlym", name: "Malayalam", nativeName: "മലയാളം", code: "ml" },
  { id: "eng_Latn", name: "English", nativeName: "English", code: "en" }
];

export const PIPELINE_STAGES = [
  { key: "audio_validation", label: "VAD & Audio Normalization" },
  { key: "speech_recognition", label: "Multilingual Whisper Speech Recognition" },
  { key: "voice_reference_prepared", label: "Voice Reference Conditioning" },
  { key: "translation_and_synthesis", label: "Many-to-Many Translation & Speech Synthesis" },
  { key: "evaluation_and_analytics", label: "Speaker Similarity & Emotion Analytics" },
  { key: "zip_packaging", label: "All-Languages Package Ready" }
];

export const EMOTION_COLORS = {
  neutral: { bg: "bg-slate-800", text: "text-slate-300", border: "border-slate-700" },
  happy: { bg: "bg-emerald-950/60", text: "text-emerald-400", border: "border-emerald-800" },
  sad: { bg: "bg-blue-950/60", text: "text-blue-400", border: "border-blue-800" },
  angry: { bg: "bg-rose-950/60", text: "text-rose-400", border: "border-rose-800" },
  fearful: { bg: "bg-amber-950/60", text: "text-amber-400", border: "border-amber-800" }
};

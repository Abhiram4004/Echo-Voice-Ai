import React, { useState } from 'react';
import { Volume2, Copy, Check, ChevronDown, ChevronUp, Star, ShieldCheck, AlertCircle } from 'lucide-react';
import AudioPlayer from './AudioPlayer';
import MetricsPanel from './MetricsPanel';

export default function AudioCard({ output, languageId }) {
  const [copied, setCopied] = useState(false);
  const [showAnalytics, setShowAnalytics] = useState(true);

  const isTelugu = languageId === 'tel_Telu';

  const handleCopyText = () => {
    if (output.translated_text) {
      navigator.clipboard.writeText(output.translated_text);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  if (output.status === 'failed') {
    return (
      <div className="rounded-2xl border border-rose-800 bg-rose-950/20 p-6 space-y-3">
        <div className="flex items-center space-x-2 text-rose-400 font-bold">
          <AlertCircle className="w-5 h-5" />
          <span>{output.language_name} Synthesis Failed</span>
        </div>
        <p className="text-xs text-rose-300 font-mono">{output.error || 'Speech synthesis failed for this target language.'}</p>
      </div>
    );
  }

  return (
    <div
      className={`rounded-2xl border p-6 space-y-4 transition-all shadow-xl ${
        isTelugu
          ? 'bg-navy-900 border-cyan-500/50 shadow-cyan-950/30 ring-1 ring-cyan-500/20'
          : 'bg-navy-900 border-navy-700/80'
      }`}
    >
      <div className="flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div
            className={`w-10 h-10 rounded-xl flex items-center justify-center font-bold text-sm ${
              isTelugu ? 'bg-cyan-500 text-navy-950 shadow-md shadow-cyan-500/20' : 'bg-navy-800 text-violet-400 border border-navy-700'
            }`}
          >
            {output.language_name.slice(0, 2).toUpperCase()}
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h3 className="text-base font-bold text-white">{output.language_name}</h3>
              {isTelugu && (
                <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-cyan-500/10 text-cyan-400 border border-cyan-500/30 flex items-center space-x-1">
                  <Star className="w-2.5 h-2.5 fill-cyan-400" />
                  <span>Primary Target</span>
                </span>
              )}
              {output.voice_conditioned && (
                <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 flex items-center space-x-1">
                  <ShieldCheck className="w-3 h-3 text-emerald-400" />
                  <span>Voice-Conditioned</span>
                </span>
              )}
            </div>
            <span className="text-xs text-slate-400 font-mono">
              24,000 Hz • {output.duration_sec?.toFixed(1) || '0.0'}s • {output.synthesis_model || 'Voice Preserved'}
            </span>
          </div>
        </div>

        {output.analytics && (
          <button
            onClick={() => setShowAnalytics(!showAnalytics)}
            className="text-xs px-2.5 py-1 rounded-lg bg-navy-800 hover:bg-navy-700 text-slate-300 hover:text-white transition flex items-center space-x-1"
          >
            <span>{showAnalytics ? 'Hide Metrics' : 'View Metrics'}</span>
            {showAnalytics ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        )}
      </div>

      {/* Translated Script Box */}
      <div className="bg-navy-950/80 border border-navy-800 rounded-xl p-4 relative group">
        <div className="flex justify-between items-start mb-1">
          <span className="text-[11px] font-mono text-slate-500 uppercase tracking-wider">
            Native Script Translation
          </span>
          {output.translated_text && (
            <button
              onClick={handleCopyText}
              className="text-[11px] text-slate-400 hover:text-cyan-400 flex items-center space-x-1 opacity-80 hover:opacity-100 transition"
            >
              {copied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
              <span>{copied ? 'Copied' : 'Copy Text'}</span>
            </button>
          )}
        </div>
        <p className="text-lg font-medium text-white leading-relaxed font-sans">
          {output.translated_text || 'Synthesizing...'}
        </p>
      </div>

      {/* Audio Player */}
      {output.audio_url && (
        <AudioPlayer
          audioUrl={output.audio_url}
          downloadFilename={`echovoice_${output.language_name.toLowerCase()}.wav`}
          languageName={output.language_name}
          durationSec={output.duration_sec || 0}
        />
      )}

      {/* Expandable Metrics Drawer */}
      {showAnalytics && output.analytics && (
        <MetricsPanel
          analytics={output.analytics}
          isSource={false}
          title={`${output.language_name} Synthesis Analytics & Cross-Lingual Evaluation`}
        />
      )}
    </div>
  );
}

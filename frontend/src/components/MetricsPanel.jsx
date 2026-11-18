import React from 'react';
import { Activity, ShieldCheck, BarChart2, Info, HeartPulse } from 'lucide-react';
import { EMOTION_COLORS } from '../constants';

export default function MetricsPanel({ analytics, isSource = false, title = "Acoustic & Research Analytics" }) {
  if (!analytics) return null;

  const { prosody, speaker_similarity, emotion } = analytics;
  const emotionStyle = emotion
    ? EMOTION_COLORS[emotion.predicted_emotion] || EMOTION_COLORS.neutral
    : EMOTION_COLORS.neutral;

  return (
    <div className="bg-navy-950/80 border border-navy-700/80 rounded-xl p-4 space-y-4">
      <div className="flex items-center justify-between border-b border-navy-800 pb-2">
        <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300 flex items-center space-x-1.5">
          <Activity className="w-3.5 h-3.5 text-cyan-400" />
          <span>{title}</span>
        </h4>
        <span className="text-[10px] text-slate-500 font-mono">
          {isSource ? 'Source Reference' : 'Synthesized Target'}
        </span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
        {/* Pitch F0 */}
        <div className="bg-navy-900/60 p-2.5 rounded-lg border border-navy-800">
          <span className="text-slate-400 block text-[11px]">Mean Pitch (F0)</span>
          <span className="text-base font-semibold text-white font-mono mt-0.5 block">
            {prosody.f0_mean.toFixed(1)} <span className="text-xs text-slate-500">Hz</span>
          </span>
          <span className="text-[10px] text-slate-500">
            Range: {prosody.f0_min.toFixed(0)} - {prosody.f0_max.toFixed(0)} Hz
          </span>
        </div>

        {/* Pitch Variation */}
        <div className="bg-navy-900/60 p-2.5 rounded-lg border border-navy-800">
          <span className="text-slate-400 block text-[11px]">Pitch Std Dev</span>
          <span className="text-base font-semibold text-white font-mono mt-0.5 block">
            ±{prosody.f0_std.toFixed(1)} <span className="text-xs text-slate-500">Hz</span>
          </span>
          <span className="text-[10px] text-slate-500">Intonation dynamic</span>
        </div>

        {/* Speech Rate */}
        <div className="bg-navy-900/60 p-2.5 rounded-lg border border-navy-800">
          <span className="text-slate-400 block text-[11px]">Speaking Rate</span>
          <span className="text-base font-semibold text-white font-mono mt-0.5 block">
            {prosody.speech_rate_syllables_per_sec.toFixed(1)} <span className="text-xs text-slate-500">syl/s</span>
          </span>
          <span className="text-[10px] text-slate-500">
            Pause: {(prosody.pause_duration_ratio * 100).toFixed(0)}%
          </span>
        </div>

        {/* Energy */}
        <div className="bg-navy-900/60 p-2.5 rounded-lg border border-navy-800">
          <span className="text-slate-400 block text-[11px]">RMS Energy</span>
          <span className="text-base font-semibold text-white font-mono mt-0.5 block">
            {prosody.rms_energy_mean.toFixed(4)}
          </span>
          <span className="text-[10px] text-slate-500">Duration: {prosody.total_duration_sec.toFixed(1)}s</span>
        </div>
      </div>

      {/* Speaker Similarity (ECAPA-TDNN) if available */}
      {speaker_similarity && (
        <div className="bg-navy-900/80 border border-cyan-900/40 rounded-lg p-3 space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-cyan-300 flex items-center space-x-1">
              <ShieldCheck className="w-3.5 h-3.5 text-cyan-400" />
              <span>ECAPA-TDNN Speaker Similarity</span>
            </span>
            <span className="text-sm font-bold font-mono text-cyan-400">
              {speaker_similarity.cosine_similarity.toFixed(4)}
            </span>
          </div>
          <p className="text-[11px] text-slate-400 leading-normal">
            {speaker_similarity.interpretation_note}
          </p>
        </div>
      )}

      {/* Deep Learning Emotion Recognition (CNN-BiLSTM) */}
      {emotion && (
        <div className="bg-navy-900/60 border border-navy-800 rounded-lg p-3 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-300 flex items-center space-x-1.5">
              <BarChart2 className="w-3.5 h-3.5 text-violet-400" />
              <span>CNN-BiLSTM Emotion Prediction</span>
            </span>
            <span
              className={`text-xs px-2.5 py-0.5 rounded-full font-semibold border capitalize ${emotionStyle.bg} ${emotionStyle.text} ${emotionStyle.border}`}
            >
              {emotion.predicted_emotion} ({(emotion.confidence * 100).toFixed(0)}%)
            </span>
          </div>

          {/* Probability distribution bars */}
          <div className="grid grid-cols-5 gap-1.5 pt-1">
            {Object.entries(emotion.probabilities).map(([emoName, prob]) => (
              <div key={emoName} className="space-y-1">
                <div className="flex justify-between text-[10px] text-slate-400 capitalize">
                  <span className="truncate">{emoName}</span>
                  <span className="font-mono">{(prob * 100).toFixed(0)}%</span>
                </div>
                <div className="w-full bg-navy-950 h-1.5 rounded-full overflow-hidden">
                  <div
                    className={`h-full rounded-full ${
                      emoName === emotion.predicted_emotion ? 'bg-violet-400' : 'bg-slate-700'
                    }`}
                    style={{ width: `${Math.min(100, Math.max(5, prob * 100))}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

import React, { useState } from 'react';
import { FileText, ChevronDown, ChevronUp, Copy, Check } from 'lucide-react';
import MetricsPanel from './MetricsPanel';

export default function TranscriptView({ transcript, sourceAnalytics }) {
  const [isExpanded, setIsExpanded] = useState(true);
  const [copied, setCopied] = useState(false);

  if (!transcript) return null;

  const handleCopy = () => {
    navigator.clipboard.writeText(transcript);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="bg-navy-900 border border-navy-700/80 rounded-2xl p-6 shadow-xl space-y-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center space-x-2">
          <FileText className="w-5 h-5 text-cyan-400" />
          <h3 className="text-base font-semibold text-white">Source English Transcript</h3>
          <span className="text-xs px-2 py-0.5 rounded-full bg-navy-800 text-slate-300 border border-navy-700">
            OpenAI Whisper (tiny)
          </span>
        </div>

        <div className="flex items-center space-x-2">
          <button
            onClick={handleCopy}
            className="text-xs px-2.5 py-1 rounded-lg bg-navy-800 hover:bg-navy-700 text-slate-300 hover:text-white transition flex items-center space-x-1"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>

          <button
            onClick={() => setIsExpanded(!isExpanded)}
            className="p-1 rounded-lg hover:bg-navy-800 text-slate-400 hover:text-white transition"
          >
            {isExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {isExpanded && (
        <div className="space-y-4">
          <div className="p-4 rounded-xl bg-navy-950/70 border border-navy-800 text-slate-200 text-sm leading-relaxed">
            "{transcript}"
          </div>

          {sourceAnalytics && (
            <MetricsPanel
              analytics={sourceAnalytics}
              isSource={true}
              title="Original Voice Acoustic Profile (Ground Truth)"
            />
          )}
        </div>
      )}
    </div>
  );
}

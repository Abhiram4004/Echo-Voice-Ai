import React from 'react';
import { Activity, Cpu, ShieldCheck, Sparkles } from 'lucide-react';

export default function Navbar({ systemStatus }) {
  return (
    <header className="border-b border-navy-700/80 bg-navy-900/90 backdrop-blur-md sticky top-0 z-50">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-cyan-500 to-violet-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
            <Sparkles className="w-5 h-5 text-navy-950" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h1 className="text-xl font-bold tracking-tight text-white">EchoVoice AI</h1>
              <span className="text-xs px-2 py-0.5 rounded-full font-mono bg-cyan-950 text-cyan-400 border border-cyan-800">
                v1.0.0 Research
              </span>
            </div>
            <p className="text-xs text-slate-400 hidden sm:block">
              Multilingual Speech-to-Speech Translation with Voice, Emotion & Prosody Preservation
            </p>
          </div>
        </div>

        <div className="flex items-center space-x-3 text-xs">
          <div className="hidden md:flex items-center space-x-2 px-3 py-1.5 rounded-lg bg-navy-800/80 border border-navy-700 text-slate-300">
            <Cpu className="w-3.5 h-3.5 text-violet-400" />
            <span>Whisper + IndicTrans2/NLLB + Neural Acoustic TTS</span>
          </div>

          <div className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-navy-800/80 border border-navy-700">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
            <span className="text-emerald-400 font-medium">
              {systemStatus?.status === 'healthy' ? 'Engine Ready' : 'System Online'}
            </span>
          </div>
        </div>
      </div>
    </header>
  );
}

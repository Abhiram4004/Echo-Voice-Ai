import React from 'react';
import { Languages, Check, Star } from 'lucide-react';
import { SUPPORTED_LANGUAGES } from '../constants';

export default function LanguageSelector({
  selectedLanguages,
  onToggleLanguage,
  onSelectAll,
  onSelectPrimaryOnly,
  sourceLanguage,
  isProcessing
}) {
  return (
    <div className="bg-navy-900 border border-navy-700/80 rounded-2xl p-6 shadow-xl space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <h2 className="text-lg font-semibold text-white flex items-center space-x-2">
            <Languages className="w-5 h-5 text-cyan-400" />
            <span>2. Select Target Languages</span>
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Select one or multiple target languages. Speech will be synthesized in your authentic voice.
          </p>
        </div>

        {/* Quick toggles */}
        <div className="flex items-center space-x-2 text-xs">
          <button
            type="button"
            onClick={onSelectPrimaryOnly}
            disabled={isProcessing}
            className="px-2.5 py-1 rounded-lg bg-navy-800 text-slate-300 hover:text-cyan-400 hover:bg-navy-700 transition disabled:opacity-50"
          >
            Telugu Primary
          </button>
          <button
            type="button"
            onClick={onSelectAll}
            disabled={isProcessing}
            className="px-2.5 py-1 rounded-lg bg-navy-800 text-slate-300 hover:text-cyan-400 hover:bg-navy-700 transition disabled:opacity-50"
          >
            Select All ({SUPPORTED_LANGUAGES.length})
          </button>
        </div>
      </div>

      {/* Language Chips Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
        {SUPPORTED_LANGUAGES.map((lang) => {
          const isSelected = selectedLanguages.includes(lang.id);
          const isSameAsSource = sourceLanguage !== 'auto' && sourceLanguage === lang.id;

          return (
            <button
              key={lang.id}
              type="button"
              onClick={() => onToggleLanguage(lang.id)}
              disabled={isProcessing}
              className={`p-4 rounded-xl border text-left transition-all relative flex flex-col justify-between ${
                isSelected
                  ? 'bg-cyan-950/40 border-cyan-500/80 text-white shadow-md shadow-cyan-950/40'
                  : 'bg-navy-800/40 border-navy-700 hover:border-slate-600 text-slate-400'
              }`}
            >
              {lang.isPrimary && (
                <div className="absolute top-3 right-3 flex items-center space-x-1 text-[10px] font-medium px-2 py-0.5 rounded-full bg-cyan-500/10 text-cyan-400 border border-cyan-500/30">
                  <Star className="w-2.5 h-2.5 fill-cyan-400" />
                  <span>Primary</span>
                </div>
              )}

              <div>
                <div className="flex items-center space-x-2">
                  <span className="font-semibold text-base">{lang.name}</span>
                  <span className="text-sm font-medium text-slate-400">({lang.nativeName})</span>
                </div>
                <div className="text-xs text-slate-500 font-mono mt-1">
                  {isSameAsSource ? 'Voice Re-synthesis' : `Flores: ${lang.id}`}
                </div>
              </div>

              <div className="mt-4 flex items-center justify-between">
                <span className="text-[11px] text-slate-400">{lang.description}</span>
                <div
                  className={`w-5 h-5 rounded-md flex items-center justify-center ${
                    isSelected ? 'bg-cyan-500 text-navy-950' : 'border border-navy-600'
                  }`}
                >
                  {isSelected && <Check className="w-3.5 h-3.5 stroke-[3]" />}
                </div>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}

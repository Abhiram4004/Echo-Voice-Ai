import React from 'react';
import { CheckCircle2, Loader2, Circle, AlertCircle } from 'lucide-react';
import { PIPELINE_STAGES } from '../constants';

export default function PipelineProgress({ stagesCompleted = [], status, error }) {
  return (
    <div className="bg-navy-900 border border-navy-700/80 rounded-2xl p-6 shadow-xl space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-white flex items-center space-x-2">
          {status === 'processing' && <Loader2 className="w-4 h-4 text-cyan-400 animate-spin" />}
          {status === 'completed' && <CheckCircle2 className="w-4 h-4 text-emerald-400" />}
          {status === 'failed' && <AlertCircle className="w-4 h-4 text-rose-400" />}
          <span>
            {status === 'processing' && 'Running Deep Learning & Speech Pipeline...'}
            {status === 'completed' && 'Speech Synthesis & Analytics Pipeline Complete'}
            {status === 'failed' && 'Pipeline Processing Failed'}
            {status === 'queued' && 'Job Queued for Processing...'}
          </span>
        </h3>
        <span className="text-xs font-mono text-cyan-400 capitalize">{status}</span>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-rose-950/40 border border-rose-800 text-rose-300 text-xs">
          {error}
        </div>
      )}

      {/* Progress Stages Bar */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
        {PIPELINE_STAGES.map((stage, idx) => {
          const isDone = stagesCompleted.includes(stage.key);
          const isCurrent =
            status === 'processing' && !isDone && (idx === 0 || stagesCompleted.includes(PIPELINE_STAGES[idx - 1].key));

          return (
            <div
              key={stage.key}
              className={`p-3 rounded-xl border text-xs flex flex-col justify-between space-y-2 transition-all ${
                isDone
                  ? 'bg-emerald-950/20 border-emerald-800/80 text-emerald-300'
                  : isCurrent
                  ? 'bg-cyan-950/40 border-cyan-500 text-cyan-300 shadow-md shadow-cyan-950/30 ring-1 ring-cyan-500/30'
                  : 'bg-navy-950/50 border-navy-800 text-slate-500'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-mono text-[10px] text-slate-500">0{idx + 1}</span>
                {isDone ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                ) : isCurrent ? (
                  <Loader2 className="w-4 h-4 text-cyan-400 animate-spin" />
                ) : (
                  <Circle className="w-4 h-4 text-slate-700" />
                )}
              </div>
              <span className="font-medium text-[11px] leading-snug">{stage.label}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

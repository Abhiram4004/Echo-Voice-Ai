import React, { useState, useEffect, useRef } from 'react';
import {
  Sparkles,
  ArrowRight,
  Download,
  AlertTriangle,
  RefreshCw,
  FolderArchive,
  Clock,
  Layers,
  Cpu
} from 'lucide-react';

import Navbar from './components/Navbar';
import AudioRecorder from './components/AudioRecorder';
import LanguageSelector from './components/LanguageSelector';
import PipelineProgress from './components/PipelineProgress';
import TranscriptView from './components/TranscriptView';
import AudioCard from './components/AudioCard';
import { SUPPORTED_LANGUAGES } from './constants';

export default function App() {
  const [systemStatus, setSystemStatus] = useState(null);
  const [selectedLanguages, setSelectedLanguages] = useState(['tel_Telu']);
  const [audioFile, setAudioFile] = useState(null);
  const [audioBlob, setAudioBlob] = useState(null);
  const [consentGiven, setConsentGiven] = useState(true);

  const [activeJob, setActiveJob] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [errorMessage, setErrorMessage] = useState(null);

  const pollingIntervalRef = useRef(null);

  // Check health on mount
  useEffect(() => {
    fetch('/api/v1/health')
      .then((res) => res.json())
      .then((data) => setSystemStatus(data))
      .catch((err) => console.warn('Backend not responding yet:', err));
  }, []);

  // Cleanup polling on unmount
  useEffect(() => {
    return () => {
      if (pollingIntervalRef.current) clearInterval(pollingIntervalRef.current);
    };
  }, []);

  const handleAudioSelected = (file, blob) => {
    setAudioFile(file);
    setAudioBlob(blob);
    setErrorMessage(null);
  };

  const handleClearAudio = () => {
    setAudioFile(null);
    setAudioBlob(null);
    setActiveJob(null);
    setErrorMessage(null);
  };

  const handleToggleLanguage = (langId) => {
    setSelectedLanguages((prev) => {
      if (prev.includes(langId)) {
        if (prev.length === 1) return prev; // Keep at least one
        return prev.filter((id) => id !== langId);
      } else {
        return [...prev, langId];
      }
    });
  };

  const handleSelectAll = () => {
    setSelectedLanguages(SUPPORTED_LANGUAGES.map((l) => l.id));
  };

  const handleSelectPrimaryOnly = () => {
    setSelectedLanguages(['tel_Telu']);
  };

  const startJobPolling = (jobId) => {
    if (pollingIntervalRef.current) clearInterval(pollingIntervalRef.current);

    pollingIntervalRef.current = setInterval(async () => {
      try {
        const res = await fetch(`/api/v1/jobs/${jobId}`);
        if (!res.ok) throw new Error('Failed to retrieve job status');
        const data = await res.json();
        setActiveJob(data);

        if (data.status === 'completed' || data.status === 'failed') {
          clearInterval(pollingIntervalRef.current);
          pollingIntervalRef.current = null;
          setIsProcessing(false);
          if (data.status === 'failed') {
            setErrorMessage(data.errors?.pipeline || 'Translation pipeline failed during execution.');
          }
        }
      } catch (err) {
        console.error('Job polling error:', err);
      }
    }, 1200);
  };

  const handleStartTranslation = async () => {
    if (!audioFile) {
      setErrorMessage('Please record your voice or upload an audio file first.');
      return;
    }
    if (selectedLanguages.length === 0) {
      setErrorMessage('Please select at least one Indic target language.');
      return;
    }

    setIsProcessing(true);
    setErrorMessage(null);
    setActiveJob(null);

    const formData = new FormData();
    formData.append('file', audioFile);
    selectedLanguages.forEach((l) => formData.append('languages', l));
    formData.append('consent', consentGiven ? 'true' : 'false');

    try {
      const res = await fetch('/api/v1/translate', {
        method: 'POST',
        body: formData
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({ detail: 'Server error' }));
        throw new Error(errData.detail || 'Failed to submit translation request');
      }

      const initialJob = await res.json();
      setActiveJob(initialJob);
      startJobPolling(initialJob.job_id);
    } catch (err) {
      console.error('Translation submission failed:', err);
      setErrorMessage(err.message);
      setIsProcessing(false);
    }
  };

  return (
    <div className="min-h-screen bg-navy-950 text-slate-100 flex flex-col font-sans">
      <Navbar systemStatus={systemStatus} />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
        {/* Research Hero Header */}
        <div className="bg-gradient-to-r from-navy-900 via-navy-900 to-navy-800/80 border border-navy-700/80 rounded-3xl p-6 sm:p-8 shadow-2xl relative overflow-hidden">
          <div className="absolute top-0 right-0 -mt-12 -mr-12 w-96 h-96 bg-cyan-500/10 rounded-full blur-3xl pointer-events-none"></div>
          <div className="relative z-10 max-w-3xl space-y-3">
            <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-cyan-950/80 border border-cyan-800/80 text-cyan-300 text-xs font-mono">
              <Sparkles className="w-3.5 h-3.5" />
              <span>Real Deep Learning Speech-to-Speech Engine</span>
            </div>
            <h1 className="text-2xl sm:text-4xl font-extrabold text-white tracking-tight leading-tight">
              Voice-Preserved Multilingual Indic Speech Translation
            </h1>
            <p className="text-sm text-slate-300 leading-relaxed">
              Speak in English. EchoVoice AI performs automatic ASR, Indic neural machine translation,
              and generates target speech in <span className="text-cyan-400 font-semibold">Telugu</span>,{' '}
              <span className="text-slate-200">Hindi</span>, <span className="text-slate-200">Tamil</span>, and{' '}
              <span className="text-slate-200">Malayalam</span>, acoustically conditioned on your voice pitch,
              prosody, and timbre without typing.
            </p>

            <div className="flex flex-wrap gap-2 pt-2 text-xs text-slate-400">
              <span className="px-2.5 py-1 rounded-md bg-navy-950/80 border border-navy-700">
                ASR: Whisper
              </span>
              <span className="px-2.5 py-1 rounded-md bg-navy-950/80 border border-navy-700">
                NMT: IndicTrans2 / NLLB-200
              </span>
              <span className="px-2.5 py-1 rounded-md bg-navy-950/80 border border-navy-700">
                TTS: Acoustic Voice Conditioning
              </span>
              <span className="px-2.5 py-1 rounded-md bg-navy-950/80 border border-navy-700">
                Similarity: ECAPA-TDNN
              </span>
              <span className="px-2.5 py-1 rounded-md bg-navy-950/80 border border-navy-700">
                Emotion: CNN-BiLSTM (Log-Mel)
              </span>
            </div>
          </div>
        </div>

        {/* Input Pipeline Section */}
        <div className="space-y-6">
          <AudioRecorder
            audioFile={audioFile}
            audioBlob={audioBlob}
            onAudioSelected={handleAudioSelected}
            onClearAudio={handleClearAudio}
            consentGiven={consentGiven}
            onConsentChange={setConsentGiven}
            isProcessing={isProcessing}
          />

          <LanguageSelector
            selectedLanguages={selectedLanguages}
            onToggleLanguage={handleToggleLanguage}
            onSelectAll={handleSelectAll}
            onSelectPrimaryOnly={handleSelectPrimaryOnly}
            isProcessing={isProcessing}
          />

          {errorMessage && (
            <div className="p-4 rounded-xl bg-rose-950/40 border border-rose-800 text-rose-300 text-sm flex items-center space-x-2">
              <AlertTriangle className="w-5 h-5 flex-shrink-0 text-rose-400" />
              <span>{errorMessage}</span>
            </div>
          )}

          {/* Action Button */}
          <div className="flex justify-center pt-2">
            <button
              onClick={handleStartTranslation}
              disabled={isProcessing || !audioFile}
              className={`w-full sm:w-auto min-w-[280px] px-8 py-4 rounded-2xl font-bold text-base transition-all shadow-xl flex items-center justify-center space-x-3 ${
                isProcessing || !audioFile
                  ? 'bg-navy-800 text-slate-500 cursor-not-allowed border border-navy-700'
                  : 'bg-gradient-to-r from-cyan-500 to-violet-600 hover:from-cyan-400 hover:to-violet-500 text-navy-950 shadow-cyan-500/25 hover:shadow-cyan-500/40 scale-100 hover:scale-[1.01] active:scale-[0.99]'
              }`}
            >
              {isProcessing ? (
                <>
                  <RefreshCw className="w-5 h-5 animate-spin text-navy-950" />
                  <span>Processing Speech Pipeline...</span>
                </>
              ) : (
                <>
                  <span>Translate with Voice Preservation</span>
                  <ArrowRight className="w-5 h-5 text-navy-950 stroke-[2.5]" />
                </>
              )}
            </button>
          </div>
        </div>

        {/* Real-time Pipeline Progress Tracker */}
        {(isProcessing || activeJob) && (
          <PipelineProgress
            stagesCompleted={activeJob?.stages_completed || []}
            status={activeJob?.status || (isProcessing ? 'processing' : 'queued')}
            error={activeJob?.errors?.pipeline}
          />
        )}

        {/* Results Section */}
        {activeJob && activeJob.status === 'completed' && (
          <div className="space-y-6 pt-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-navy-800 pb-4">
              <div>
                <h2 className="text-xl font-bold text-white flex items-center space-x-2">
                  <span>Synthesized Multilingual Outputs</span>
                </h2>
                <div className="flex items-center space-x-3 text-xs text-slate-400 mt-1">
                  <span className="flex items-center space-x-1">
                    <Clock className="w-3.5 h-3.5 text-cyan-400" />
                    <span>Inference Time: {activeJob.total_processing_time_sec}s</span>
                  </span>
                  <span>•</span>
                  <span>{Object.keys(activeJob.outputs).length} Indic Languages Synthesized</span>
                </div>
              </div>

              {/* Download All ZIP */}
              <a
                href={`/api/v1/jobs/${activeJob.job_id}/download-all`}
                download={`echovoice_translated_speech_${activeJob.job_id.slice(0, 8)}.zip`}
                className="inline-flex items-center space-x-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-cyan-600 hover:from-cyan-400 hover:to-cyan-500 text-navy-950 font-bold text-sm shadow-lg shadow-cyan-500/20 transition"
              >
                <FolderArchive className="w-4 h-4" />
                <span>Download All (ZIP)</span>
              </a>
            </div>

            {/* Source English Ground Truth */}
            {activeJob.source_transcript && (
              <TranscriptView
                transcript={activeJob.source_transcript}
                sourceAnalytics={activeJob.source_analytics}
              />
            )}

            {/* Target Language Speech Outputs */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {Object.entries(activeJob.outputs).map(([langId, output]) => (
                <AudioCard key={langId} output={output} languageId={langId} />
              ))}
            </div>
          </div>
        )}
      </main>

      <footer className="border-t border-navy-800/80 bg-navy-900/60 py-6 mt-16 text-center text-xs text-slate-500 space-y-1">
        <p>EchoVoice AI — Multilingual Speech-to-Speech Translation Research Platform</p>
        <p className="text-[11px] text-slate-600 font-mono">
          AI4Bharat IndicTrans2/F5 Candidate • SpeechBrain ECAPA-TDNN • TensorFlow/Keras CNN-BiLSTM
        </p>
      </footer>
    </div>
  );
}

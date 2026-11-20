import React, { useState, useRef, useEffect } from 'react';
import { Mic, Square, Upload, Play, Pause, Trash2, ShieldAlert, Volume2, Globe, Sparkles } from 'lucide-react';
import { convertBlobToWav } from '../utils/audioEncoder';
import { SOURCE_LANGUAGES } from '../constants';

export default function AudioRecorder({
  audioFile,
  audioBlob,
  onAudioSelected,
  onClearAudio,
  sourceLanguage,
  onSourceLanguageChange,
  consentGiven,
  onConsentChange,
  isProcessing
}) {
  const [isRecording, setIsRecording] = useState(false);
  const [recordingDuration, setRecordingDuration] = useState(0);
  const [isPlayingPreview, setIsPlayingPreview] = useState(false);
  const [permissionError, setPermissionError] = useState(null);
  const [audioUrl, setAudioUrl] = useState(null);

  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const timerIntervalRef = useRef(null);
  const previewAudioRef = useRef(null);
  const fileInputRef = useRef(null);

  // Sync audio URL when audioBlob or audioFile changes
  useEffect(() => {
    if (audioBlob) {
      const url = URL.createObjectURL(audioBlob);
      setAudioUrl(url);
      return () => URL.revokeObjectURL(url);
    } else if (audioFile) {
      const url = URL.createObjectURL(audioFile);
      setAudioUrl(url);
      return () => URL.revokeObjectURL(url);
    } else {
      setAudioUrl(null);
    }
  }, [audioBlob, audioFile]);

  // Clean up timer on unmount
  useEffect(() => {
    return () => {
      if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
    };
  }, []);

  const startRecording = async () => {
    setPermissionError(null);
    audioChunksRef.current = [];
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          sampleRate: 16000,
          echoCancellation: true,
          noiseSuppression: true
        }
      });

      const mediaRecorder = new MediaRecorder(stream, {
        mimeType: MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : ''
      });
      mediaRecorderRef.current = mediaRecorder;

      mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      mediaRecorder.onstop = async () => {
        const mime = mediaRecorder.mimeType || 'audio/webm';
        const rawBlob = new Blob(audioChunksRef.current, { type: mime });
        
        try {
          // Convert browser WebM audio to standard 16kHz PCM WAV
          const wavBlob = await convertBlobToWav(rawBlob, 16000);
          const wavFile = new File([wavBlob], `mic_recording_${Date.now()}.wav`, { type: 'audio/wav' });
          onAudioSelected(wavFile, wavBlob);
        } catch (convErr) {
          console.warn('WAV conversion fallback to raw blob:', convErr);
          const fallbackFile = new File([rawBlob], `mic_recording_${Date.now()}.webm`, { type: mime });
          onAudioSelected(fallbackFile, rawBlob);
        }

        // Stop audio tracks
        stream.getTracks().forEach((track) => track.stop());
      };

      mediaRecorder.start(250);
      setIsRecording(true);
      setRecordingDuration(0);

      timerIntervalRef.current = setInterval(() => {
        setRecordingDuration((prev) => {
          if (prev >= 60) {
            stopRecording();
            return 60;
          }
          return prev + 1;
        });
      }, 1000);
    } catch (err) {
      console.error('Microphone error:', err);
      setPermissionError(
        err.name === 'NotAllowedError'
          ? 'Microphone permission was denied. Please allow microphone access in your browser settings.'
          : `Failed to access microphone: ${err.message}`
      );
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      if (timerIntervalRef.current) {
        clearInterval(timerIntervalRef.current);
        timerIntervalRef.current = null;
      }
    }
  };

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      if (file.size > 25 * 1024 * 1024) {
        alert('File size exceeds the 25 MB limit.');
        return;
      }
      onAudioSelected(file, file);
    }
  };

  const togglePreviewPlay = () => {
    if (!previewAudioRef.current) return;
    if (isPlayingPreview) {
      previewAudioRef.current.pause();
      setIsPlayingPreview(false);
    } else {
      previewAudioRef.current.play();
      setIsPlayingPreview(true);
    }
  };

  const formatTime = (seconds) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  };

  return (
    <div className="bg-navy-900 border border-navy-700/80 rounded-2xl p-6 shadow-xl space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-white flex items-center space-x-2">
            <span>1. Spoken Audio Input</span>
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Speak in Telugu, Hindi, Tamil, Malayalam, or English via microphone or upload an audio file (0.5s - 60s).
          </p>
        </div>
        {audioUrl && (
          <button
            onClick={onClearAudio}
            disabled={isProcessing}
            className="text-xs text-slate-400 hover:text-rose-400 flex items-center space-x-1 px-2.5 py-1 rounded-lg hover:bg-navy-800 transition disabled:opacity-50 self-start sm:self-auto"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>Clear Audio</span>
          </button>
        )}
      </div>

      {/* Source Language Selection Bar */}
      <div className="space-y-2">
        <label className="text-xs font-semibold text-slate-300 flex items-center space-x-1.5">
          <Globe className="w-3.5 h-3.5 text-cyan-400" />
          <span>Input Language:</span>
        </label>
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
          {SOURCE_LANGUAGES.map((lang) => {
            const isSelected = sourceLanguage === lang.id;
            return (
              <button
                key={lang.id}
                type="button"
                onClick={() => onSourceLanguageChange(lang.id)}
                disabled={isProcessing}
                className={`px-3 py-2 rounded-xl text-xs font-medium border text-center transition flex flex-col items-center justify-center space-y-0.5 ${
                  isSelected
                    ? 'bg-cyan-950/60 border-cyan-500 text-white shadow-sm shadow-cyan-950/40 ring-1 ring-cyan-500/30'
                    : 'bg-navy-800/40 border-navy-700 hover:border-slate-600 text-slate-400'
                }`}
              >
                <div className="flex items-center space-x-1">
                  {lang.id === 'auto' && <Sparkles className="w-3 h-3 text-cyan-400" />}
                  <span className="font-semibold">{lang.name}</span>
                </div>
                {lang.id !== 'auto' && (
                  <span className="text-[10px] text-slate-500">{lang.nativeName}</span>
                )}
              </button>
            );
          })}
        </div>
      </div>

      {permissionError && (
        <div className="bg-rose-950/40 border border-rose-800/80 text-rose-300 text-xs p-3 rounded-xl flex items-start space-x-2">
          <ShieldAlert className="w-4 h-4 text-rose-400 flex-shrink-0 mt-0.5" />
          <span>{permissionError}</span>
        </div>
      )}

      {/* Record & Upload Controls */}
      {!audioUrl ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {/* Mic Button */}
          <button
            type="button"
            onClick={isRecording ? stopRecording : startRecording}
            disabled={isProcessing}
            className={`flex flex-col items-center justify-center p-6 rounded-xl border-2 transition-all ${
              isRecording
                ? 'bg-rose-950/30 border-rose-500 text-rose-400 shadow-lg shadow-rose-900/20 animate-pulse'
                : 'bg-navy-800/60 border-navy-700 hover:border-cyan-500/60 hover:bg-navy-800 text-slate-200'
            }`}
          >
            <div
              className={`w-14 h-14 rounded-full flex items-center justify-center mb-3 ${
                isRecording ? 'bg-rose-500 text-white' : 'bg-cyan-500/10 text-cyan-400 border border-cyan-500/30'
              }`}
            >
              {isRecording ? <Square className="w-6 h-6" /> : <Mic className="w-7 h-7" />}
            </div>
            <span className="font-medium text-sm">
              {isRecording ? 'Stop Recording' : 'Record from Microphone'}
            </span>
            <span className="text-xs text-slate-400 mt-1 font-mono">
              {isRecording ? `Recording: ${formatTime(recordingDuration)}` : 'Click to start speaking naturally'}
            </span>
          </button>

          {/* Upload Button */}
          <div
            onClick={() => fileInputRef.current?.click()}
            className="flex flex-col items-center justify-center p-6 rounded-xl border-2 border-dashed border-navy-700 hover:border-violet-500/60 bg-navy-800/40 hover:bg-navy-800 transition cursor-pointer text-slate-300"
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".wav,.mp3,.m4a,.ogg,.webm,.flac"
              onChange={handleFileUpload}
              className="hidden"
            />
            <div className="w-14 h-14 rounded-full bg-violet-500/10 text-violet-400 border border-violet-500/30 flex items-center justify-center mb-3">
              <Upload className="w-7 h-7" />
            </div>
            <span className="font-medium text-sm">Upload Spoken Audio File</span>
            <span className="text-xs text-slate-400 mt-1">WAV, MP3, M4A, OGG (Max 25MB)</span>
          </div>
        </div>
      ) : (
        /* Source Audio Preview Player */
        <div className="bg-navy-800/60 border border-navy-700 rounded-xl p-4 flex flex-col sm:flex-row items-center justify-between gap-4">
          <div className="flex items-center space-x-3 w-full sm:w-auto">
            <button
              onClick={togglePreviewPlay}
              className="w-12 h-12 rounded-xl bg-cyan-500 text-navy-950 flex items-center justify-center font-bold hover:bg-cyan-400 transition shadow-lg shadow-cyan-500/20"
            >
              {isPlayingPreview ? <Pause className="w-5 h-5" /> : <Play className="w-5 h-5 ml-0.5" />}
            </button>
            <div>
              <div className="text-sm font-medium text-white flex items-center space-x-2">
                <Volume2 className="w-4 h-4 text-cyan-400" />
                <span className="truncate max-w-[200px] sm:max-w-xs">{audioFile?.name || 'Voice Recording'}</span>
              </div>
              <span className="text-xs text-slate-400 font-mono">
                {audioFile?.size ? `${(audioFile.size / (1024 * 1024)).toFixed(2)} MB • Ready for pipeline` : 'Ready for pipeline'}
              </span>
            </div>
          </div>

          <audio
            ref={previewAudioRef}
            src={audioUrl}
            onEnded={() => setIsPlayingPreview(false)}
            onPause={() => setIsPlayingPreview(false)}
            className="w-full sm:w-64 h-8"
            controls
          />
        </div>
      )}

      {/* Voice Conditioning Speaker Consent Disclosure */}
      <div className="bg-navy-950/70 border border-navy-700/80 rounded-xl p-4">
        <label className="flex items-start space-x-3 cursor-pointer">
          <input
            type="checkbox"
            checked={consentGiven}
            onChange={(e) => onConsentChange(e.target.checked)}
            disabled={isProcessing}
            className="mt-1 w-4 h-4 rounded bg-navy-800 border-navy-600 text-cyan-500 focus:ring-cyan-500/30"
          />
          <div className="text-xs space-y-1">
            <span className="font-semibold text-slate-200">
              I consent to EchoVoice AI analyzing my genuine voice acoustics
            </span>
            <p className="text-slate-400 leading-relaxed">
              I authorize the extraction of fundamental pitch (F0), tempo, and vocal tract timbre from this audio
              solely to condition speech synthesis in the requested target languages. I verify that this is my own
              voice or audio used with explicit speaker consent.
            </p>
          </div>
        </label>
      </div>
    </div>
  );
}

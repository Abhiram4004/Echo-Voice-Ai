import React, { useState, useEffect, useRef } from 'react';
import {
  Mic,
  Square,
  Upload,
  Play,
  Pause,
  Trash2,
  Check,
  UserCheck,
  Shield,
  AlertCircle,
  RefreshCw,
  Plus,
  ChevronDown,
  ChevronUp
} from 'lucide-react';
import { convertBlobToWav } from '../utils/audioEncoder';

export default function VoiceProfilePanel({
  activeProfileId,
  onSelectProfile,
  isProcessing
}) {
  const [profiles, setProfiles] = useState([]);
  const [isOpen, setIsOpen] = useState(false);
  const [isEnrolling, setIsEnrolling] = useState(false);
  const [profileName, setProfileName] = useState('My Voice Profile');
  const [consentGiven, setConsentGiven] = useState(true);
  const [customTranscript, setCustomTranscript] = useState('');

  const [isRecording, setIsRecording] = useState(false);
  const [recordingDuration, setRecordingDuration] = useState(0);
  const [enrollAudioFile, setEnrollAudioFile] = useState(null);
  const [enrollAudioBlob, setEnrollAudioBlob] = useState(null);
  const [audioUrl, setAudioUrl] = useState(null);
  const [isPlayingPreview, setIsPlayingPreview] = useState(false);
  const [statusMessage, setStatusMessage] = useState(null);

  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const timerIntervalRef = useRef(null);
  const previewAudioRef = useRef(null);
  const fileInputRef = useRef(null);

  const loadProfiles = async () => {
    try {
      const res = await fetch('/api/v1/voice-profiles');
      if (res.ok) {
        const data = await res.json();
        setProfiles(data);
        if (data.length > 0 && !activeProfileId) {
          onSelectProfile(data[0].profile_id);
        }
      }
    } catch (err) {
      console.warn('Failed loading voice profiles:', err);
    }
  };

  useEffect(() => {
    loadProfiles();
  }, []);

  useEffect(() => {
    if (enrollAudioBlob) {
      const url = URL.createObjectURL(enrollAudioBlob);
      setAudioUrl(url);
      return () => URL.revokeObjectURL(url);
    } else if (enrollAudioFile) {
      const url = URL.createObjectURL(enrollAudioFile);
      setAudioUrl(url);
      return () => URL.revokeObjectURL(url);
    } else {
      setAudioUrl(null);
    }
  }, [enrollAudioBlob, enrollAudioFile]);

  const startRecording = async () => {
    setStatusMessage(null);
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
          const wavBlob = await convertBlobToWav(rawBlob, 16000);
          const wavFile = new File([wavBlob], `profile_sample_${Date.now()}.wav`, { type: 'audio/wav' });
          setEnrollAudioFile(wavFile);
          setEnrollAudioBlob(wavBlob);
        } catch {
          const fallbackFile = new File([rawBlob], `profile_sample_${Date.now()}.webm`, { type: mime });
          setEnrollAudioFile(fallbackFile);
          setEnrollAudioBlob(rawBlob);
        }
        stream.getTracks().forEach((track) => track.stop());
      };

      mediaRecorder.start(250);
      setIsRecording(true);
      setRecordingDuration(0);

      timerIntervalRef.current = setInterval(() => {
        setRecordingDuration((prev) => {
          if (prev >= 30) {
            stopRecording();
            return 30;
          }
          return prev + 1;
        });
      }, 1000);
    } catch (err) {
      setStatusMessage({ type: 'error', text: `Microphone access failed: ${err.message}` });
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
      setEnrollAudioFile(file);
      setEnrollAudioBlob(file);
    }
  };

  const handleSaveProfile = async () => {
    if (!enrollAudioFile) {
      setStatusMessage({ type: 'error', text: 'Please record or upload a voice sample first.' });
      return;
    }
    if (!consentGiven) {
      setStatusMessage({ type: 'error', text: 'Explicit consent is required to store your voice profile.' });
      return;
    }

    setIsEnrolling(true);
    setStatusMessage(null);

    const formData = new FormData();
    formData.append('file', enrollAudioFile);
    formData.append('name', profileName || 'My Voice Profile');
    formData.append('consent', 'true');
    if (customTranscript.trim()) {
      formData.append('transcript', customTranscript.trim());
    }

    try {
      const res = await fetch('/api/v1/voice-profiles/enroll', {
        method: 'POST',
        body: formData
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({ detail: 'Failed to enroll voice profile.' }));
        throw new Error(errData.detail || 'Enrollment failed.');
      }

      const newProfile = await res.json();
      setProfiles((prev) => [newProfile, ...prev]);
      onSelectProfile(newProfile.profile_id);
      setStatusMessage({ type: 'success', text: `Voice profile '${newProfile.name}' enrolled successfully! (Median F0: ${newProfile.f0_median} Hz)` });
      setEnrollAudioFile(null);
      setEnrollAudioBlob(null);
      setCustomTranscript('');
    } catch (err) {
      setStatusMessage({ type: 'error', text: err.message });
    } finally {
      setIsEnrolling(false);
    }
  };

  const handleDeleteProfile = async (profileId, e) => {
    e.stopPropagation();
    if (!confirm('Are you sure you want to permanently delete this enrolled voice profile?')) return;

    try {
      const res = await fetch(`/api/v1/voice-profiles/${profileId}`, { method: 'DELETE' });
      if (res.ok) {
        setProfiles((prev) => prev.filter((p) => p.profile_id !== profileId));
        if (activeProfileId === profileId) {
          const remaining = profiles.filter((p) => p.profile_id !== profileId);
          onSelectProfile(remaining.length > 0 ? remaining[0].profile_id : null);
        }
      }
    } catch (err) {
      console.error('Delete profile error:', err);
    }
  };

  const activeProfile = profiles.find((p) => p.profile_id === activeProfileId);

  return (
    <div className="bg-navy-900 border border-navy-700/80 rounded-2xl p-6 shadow-xl space-y-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="w-9 h-9 rounded-xl bg-violet-500/10 border border-violet-500/30 flex items-center justify-center text-violet-400">
            <UserCheck className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-lg font-semibold text-white flex items-center space-x-2">
              <span>Authorized Speaker Voice Profile</span>
              {activeProfile && (
                <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-cyan-950 text-cyan-300 border border-cyan-800">
                  Active Profile: {activeProfile.name}
                </span>
              )}
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Condition output speech on your genuine voice acoustics. Record an authorized 10–30s reference clip once and reuse across jobs.
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setIsOpen(!isOpen)}
          className="px-3 py-1.5 rounded-lg bg-navy-800 hover:bg-navy-700 text-slate-300 text-xs font-medium flex items-center space-x-1.5 transition"
        >
          <span>{isOpen ? 'Close Enrollment' : profiles.length > 0 ? 'Manage Profiles' : '+ Enroll My Voice'}</span>
          {isOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>
      </div>

      {/* Active Profile Status Badge */}
      {!isOpen && activeProfile && (
        <div className="flex flex-wrap items-center justify-between gap-3 p-3.5 rounded-xl bg-navy-800/40 border border-navy-700/80 text-xs text-slate-300">
          <div className="flex items-center space-x-2.5">
            <div className="w-2.5 h-2.5 rounded-full bg-emerald-400 animate-pulse" />
            <span className="font-semibold text-white">{activeProfile.name}</span>
            <span className="text-slate-500 font-mono">•</span>
            <span className="font-mono text-cyan-400">F0: {activeProfile.f0_median} Hz</span>
            <span className="text-slate-500 font-mono">•</span>
            <span>Duration: {activeProfile.duration_sec}s</span>
          </div>

          <div className="flex items-center space-x-2">
            <button
              onClick={() => onSelectProfile(null)}
              className="text-[11px] text-slate-400 hover:text-slate-200 underline"
            >
              Use One-Time Clip Instead
            </button>
          </div>
        </div>
      )}

      {/* Expanded Enrollment & Profile Management Area */}
      {isOpen && (
        <div className="space-y-5 pt-3 border-t border-navy-800">
          {/* List of Enrolled Profiles */}
          {profiles.length > 0 && (
            <div className="space-y-2">
              <label className="text-xs font-semibold text-slate-300">Select Voice Profile for Conditioning:</label>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {profiles.map((prof) => {
                  const isSelected = prof.profile_id === activeProfileId;
                  return (
                    <div
                      key={prof.profile_id}
                      onClick={() => onSelectProfile(prof.profile_id)}
                      className={`p-3 rounded-xl border text-left cursor-pointer transition flex items-center justify-between ${
                        isSelected
                          ? 'bg-cyan-950/40 border-cyan-500/80 text-white shadow-md'
                          : 'bg-navy-800/50 border-navy-700 hover:border-slate-600 text-slate-300'
                      }`}
                    >
                      <div>
                        <div className="font-semibold text-sm flex items-center space-x-1.5">
                          <span>{prof.name}</span>
                          {isSelected && <span className="text-[10px] text-cyan-400 bg-cyan-950 px-1.5 py-0.2 rounded border border-cyan-800">Active</span>}
                        </div>
                        <div className="text-[11px] text-slate-400 font-mono mt-0.5">
                          Median Pitch: {prof.f0_median} Hz • {prof.duration_sec}s
                        </div>
                      </div>

                      <div className="flex items-center space-x-2">
                        <button
                          type="button"
                          onClick={(e) => handleDeleteProfile(prof.profile_id, e)}
                          title="Delete Profile"
                          className="p-1.5 rounded-lg text-slate-500 hover:text-rose-400 hover:bg-navy-800 transition"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* New Enrollment Recorder */}
          <div className="bg-navy-950/70 border border-navy-800 rounded-xl p-4 space-y-4">
            <h3 className="text-sm font-bold text-white flex items-center space-x-2">
              <Plus className="w-4 h-4 text-cyan-400" />
              <span>Enroll New Reference Voice (10–30s clean sample)</span>
            </h3>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="text-xs text-slate-400 block mb-1">Profile Name:</label>
                <input
                  type="text"
                  value={profileName}
                  onChange={(e) => setProfileName(e.target.value)}
                  placeholder="e.g. User Studio Voice"
                  className="w-full px-3 py-2 rounded-lg bg-navy-800 border border-navy-700 text-sm text-white focus:outline-none focus:border-cyan-500"
                />
              </div>

              <div>
                <label className="text-xs text-slate-400 block mb-1">Optional Reference Transcript:</label>
                <input
                  type="text"
                  value={customTranscript}
                  onChange={(e) => setCustomTranscript(e.target.value)}
                  placeholder="Leave blank for automatic Whisper transcription"
                  className="w-full px-3 py-2 rounded-lg bg-navy-800 border border-navy-700 text-sm text-white focus:outline-none focus:border-cyan-500"
                />
              </div>
            </div>

            {/* Record / Upload Buttons */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <button
                type="button"
                onClick={isRecording ? stopRecording : startRecording}
                disabled={isEnrolling}
                className={`flex items-center justify-center space-x-2 p-3 rounded-xl border text-sm font-medium transition ${
                  isRecording
                    ? 'bg-rose-950/40 border-rose-500 text-rose-400 animate-pulse'
                    : 'bg-navy-800 border-navy-700 hover:border-cyan-500 text-slate-200'
                }`}
              >
                {isRecording ? <Square className="w-4 h-4" /> : <Mic className="w-4 h-4 text-cyan-400" />}
                <span>{isRecording ? `Stop Recording (${recordingDuration}s / 30s)` : 'Record 10–30s Reference'}</span>
              </button>

              <div
                onClick={() => fileInputRef.current?.click()}
                className="flex items-center justify-center space-x-2 p-3 rounded-xl border border-dashed border-navy-700 hover:border-violet-500 bg-navy-800/40 text-sm text-slate-300 cursor-pointer transition"
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".wav,.mp3,.m4a"
                  onChange={handleFileUpload}
                  className="hidden"
                />
                <Upload className="w-4 h-4 text-violet-400" />
                <span>Upload Audio Reference</span>
              </div>
            </div>

            {/* Audio Preview */}
            {audioUrl && (
              <div className="flex items-center justify-between p-3 rounded-xl bg-navy-800/60 border border-navy-700">
                <span className="text-xs text-slate-300 font-mono">
                  {enrollAudioFile?.name || 'Voice sample ready'} ({enrollAudioFile?.size ? `${(enrollAudioFile.size / 1024).toFixed(0)} KB` : ''})
                </span>
                <audio ref={previewAudioRef} src={audioUrl} controls className="h-8 max-w-[200px]" />
              </div>
            )}

            {/* Consent Toggle */}
            <div className="flex items-start space-x-2.5 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={consentGiven}
                onChange={(e) => setConsentGiven(e.target.checked)}
                className="mt-0.5 rounded bg-navy-800 border-navy-600 text-cyan-500"
              />
              <span className="leading-tight">
                I explicitly consent to storing this clean voice sample locally for reference-conditioned voice synthesis across translation jobs.
              </span>
            </div>

            {statusMessage && (
              <div
                className={`p-3 rounded-lg text-xs flex items-center space-x-2 ${
                  statusMessage.type === 'error'
                    ? 'bg-rose-950/40 border border-rose-800 text-rose-300'
                    : 'bg-emerald-950/40 border border-emerald-800 text-emerald-300'
                }`}
              >
                {statusMessage.type === 'error' ? <AlertCircle className="w-4 h-4 flex-shrink-0" /> : <Check className="w-4 h-4 flex-shrink-0" />}
                <span>{statusMessage.text}</span>
              </div>
            )}

            <button
              type="button"
              onClick={handleSaveProfile}
              disabled={isEnrolling || !enrollAudioFile}
              className={`w-full py-2.5 rounded-xl text-xs font-bold transition flex items-center justify-center space-x-2 ${
                isEnrolling || !enrollAudioFile
                  ? 'bg-navy-800 text-slate-500 cursor-not-allowed'
                  : 'bg-gradient-to-r from-cyan-500 to-violet-600 hover:from-cyan-400 hover:to-violet-500 text-navy-950 shadow-md'
              }`}
            >
              {isEnrolling ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  <span>Validating & Profiling Voice...</span>
                </>
              ) : (
                <>
                  <Check className="w-4 h-4" />
                  <span>Save & Activate Voice Profile</span>
                </>
              )}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

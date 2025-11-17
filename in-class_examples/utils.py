import soundfile as sf
import numpy as np
from scipy.signal import butter, lfilter, iirnotch, freqz
import matplotlib.pyplot as plt
import numpy as np
import mido
from mido import Message, MidiFile, MidiTrack
import os
import time
import pygame


def gen_sound(f0, amp_factor, sr, duration, output_path):
    # generate time axis (i.e., from 0 to the last sample)
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    # generate sine wave
    sine_wave = amp_factor * np.sin(2 * np.pi * f0 * t)

    # export audio
    output_filename = f'{output_path}/{f0}_{amp_factor}.wav'
    sf.write(output_filename, sine_wave, sr)
    print(f"Successfully exported audio {output_filename}")

# filter functions
def lowpass(cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

def highpass(cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    return b, a

def bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def notch_filter(freq, fs, Q=30):
    # freq: target frequency to remove
    b, a = iirnotch(freq/(fs/2), Q)
    return b, a

def apply_filter(data, b, a):
    return lfilter(b, a, data)

def plot_freq_response(sr, lp_cutoff, hp_cutoff, freq_range, notch_freq):
    # frequency response for each filter
    plt.figure(figsize=(10,6))
    
    filters = {
        'Low-pass': lowpass(lp_cutoff, sr),
        'High-pass': highpass(hp_cutoff, sr),
        'Band-pass': bandpass(freq_range[0], freq_range[1], sr),
        'Notch': notch_filter(notch_freq, sr)
    }

    for i, (name, (b, a)) in enumerate(filters.items(), 1):
        w, h = freqz(b, a, worN=8000)
        plt.subplot(2,2,i)
        plt.plot((sr * 0.5 / np.pi) * w, abs(h))
        plt.title(f"{name} Filter Frequency Response")
        plt.xlabel('Frequency [Hz]')
        plt.ylabel('Gain')
        plt.grid(True)

    plt.tight_layout()
    plt.show()

def compressor(audio, sr, threshold=-20.0, ratio=4.0, attack_ms=10, release_ms=100):
    """
    audio: input audio signal
    sr: sampling rate in Hz
    threshold: threshold in dB where compression begins
    ratio: compression ratio (e.g. 4.0 -> 4:1)
    attack_ms: attack time in milliseconds.
    release_ms: release time in milliseconds.
    """

    # convert attack/release times to coefficients
    attack_coeff = np.exp(-1.0 / (sr * attack_ms / 1000.0))
    release_coeff = np.exp(-1.0 / (sr * release_ms / 1000.0))

    # compute envelope (RMS detector)
    abs_audio = np.abs(audio)
    envelope = np.zeros_like(audio)
    for i in range(1, len(audio)):
        if abs_audio[i] > envelope[i-1]:
            envelope[i] = attack_coeff * envelope[i-1] + (1 - attack_coeff) * abs_audio[i]
        else:
            envelope[i] = release_coeff * envelope[i-1] + (1 - release_coeff) * abs_audio[i]
    
    # convert envelope to dB scale
    envelope_db = 20 * np.log10(envelope + 1e-6)
    
    # gain computation in dB
    gain_db = np.zeros_like(envelope_db)
    over_threshold = envelope_db > threshold
    gain_db[over_threshold] = (threshold - envelope_db[over_threshold]) * (1 - 1/ratio)
    
    # smooth gain changes (optional)
    gain = 10 ** (gain_db / 20)
    
    # apply gain to audio
    compressed_audio = audio * gain
    
    return compressed_audio

def delay(audio, sr, delay_time=0.3, feedback=0.4, mix=0.5):
    """
    audio: input audio signal
    sr: sample rate in Hz
    delay_time: delay time in seconds
    feedback: feedback amount (0 to <1)
    mix: wet/dry mix (0=dry, 1=fully wet)
    """

    delay_samples = int(sr * delay_time)
    out = np.zeros(len(audio) + delay_samples)
    
    # copy dry signal
    out[:len(audio)] = audio
    
    # apply feedback delay
    for i in range(delay_samples, len(out)):
        out[i] += feedback * out[i - delay_samples]
    
    # mix dry/wet and trim to original length
    wet = out[:len(audio)]
    return (1 - mix) * audio + mix * wet

def reverb(audio, sr, reverb_time=0.5, decay=0.5, damping=0.2, mix=0.5):
    """
    audio: input audio signal
    sr: sample rate in Hz
    reverb_time: approximate length of reverb in seconds
    decay: decay factor (0 < decay < 1)
    damping: high-frequency damping (0 = none, 1 = strong)
    mix: wet/dry mix (0=dry, 1=fully wet)
    """

    n = int(sr * reverb_time)
    
    # exponential decay
    impulse = decay ** np.linspace(0, n, n)
    
    # simple high-frequency damping filter
    b = [1 - damping]
    a = [1, -damping]
    impulse = lfilter(b, a, impulse)
    
    # convolve with audio
    reverb_signal = np.convolve(audio, impulse, mode='full')[:len(audio)]
    
    # mix dry/wet

    return (1 - mix) * audio + mix * reverb_signal

def chorus(audio, sr, depth=0.003, rate=1.5, mix=0.5):
    """
    audio: input audio signal
    sr: sample rate in Hz
    depth: max delay in seconds
    rate: modulation frequency in Hz
    dry_wet: 0 = fully dry, 1 = fully wet
    """
    n = len(audio)
    max_delay_samples = int(depth * sr)
    
    # LFO modulation for delay
    lfo = (depth * sr / 2) * (1 + np.sin(2 * np.pi * rate * np.arange(n) / sr))
    
    # Pre-pad audio
    padded_audio = np.pad(audio, (max_delay_samples + 1, 0))  # +1 to avoid zero index
    
    # Initialize wet signal
    wet = np.zeros_like(audio)
    
    for i in range(n):
        d = int(lfo[i])
        # Linear interpolation to smooth delay
        frac = lfo[i] - d
        delayed = (1 - frac) * padded_audio[i + max_delay_samples - d] + frac * padded_audio[i + max_delay_samples - d - 1]
        wet[i] = delayed
    
    # Mix dry/wet
    out = (1 - mix) * audio + mix * wet
    
    # Normalise to prevent clipping
    max_val = np.max(np.abs(out))
    if max_val > 1.0:
        out /= max_val
    
    return out

# distortion
def distortion(audio, gain=10, threshold=0.5, mix=0.5, output_gain=0.7):
    """
    audio: input audio signal
    gain: pre-gain applied before clipping
    threshold: clipping threshold (0 < threshold <= 1)
    dry_wet: blend of original and distorted signal
    output_gain: final output gain to prevent excessive loudness
    """

    # apply gain
    x = audio * gain
    
    # hard clipping
    x_clipped = np.clip(x, -threshold, threshold)
    
    # mix dry/wet
    out = (1 - mix) * audio + mix * x_clipped
    
    # scale to safe output level
    out *= output_gain
    
    return out
    
# normalize loudness and save
def save_audio(filename, data, sr):
    data = data / np.max(np.abs(data))
    sf.write(filename, data, sr)

# save melody as MIDI using mido
def save_melody_midi(melody, filename, tempo=120):
    mid = MidiFile()
    track = MidiTrack()
    mid.tracks.append(track)
    
    track.append(mido.MetaMessage('set_tempo', tempo=mido.bpm2tempo(tempo)))
    
    time = 480  # ticks per beat for quarter notes
    for note in melody:
        # Note on
        track.append(Message('note_on', note=note, velocity=100, time=0))
        # Note off
        track.append(Message('note_off', note=note, velocity=100, time=time))
    
    mid.save(filename)
    print(f"MIDI saved to {filename}")

def play_midi(filename):
    pygame.init()

    pygame.mixer.music.load(filename)
    pygame.mixer.music.play()
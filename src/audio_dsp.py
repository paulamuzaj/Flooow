import numpy as np
import librosa
import scipy.signal as signal

#Digital Signal Processing (DSP) engine for audio feature extraction.

#zamiana surowego pliku audio na dwie macierze cech: spektrogram melowy i obwiednia Hilberta
#transformata Fouriera, czyli rozkład energii na częstotliwości składowe.

#Hilbert_envelope patrzy na siłę pulsu basu w czasie (klatki_czasowe,)
#Mel_spectrogram patrzy na rozkład energii w czasie i częstotliwości, czyli jak zmienia się barwa dźwięku. (pasma_częstotliwościowe, klatki_czasowe)
class AudioNeuralProcessor:
    def __init__(self, sample_rate=22050, n_fft=2048, hop_length=512, n_mels=128):#częstotliwość próbkowania, rozmiar okna FFT (rozdzielczość częstotliwościowa), rozdzielnosć czasowa (ilość próbek między kolejnymi ramkami)
        """
        Initializes the Digital Signal Processing engine.

        Parameters:
        - sample_rate: Number of audio samples per second.
        - n_fft: Window size for the Short-Time Fourier Transform.
        - hop_length: Number of audio samples between successive frames.
        - n_mels: Number of Mel frequency bands for the spectrogram.
        """
        self.sr = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels

    def load_audio(self, file_path):
            """Loads an audio file and normalizes its amplitude to prevent clipping/explosions."""
            y, _ = librosa.load(file_path, sr=self.sr)
            
            # Normalize the signal to a tight float range [-1.0, 1.0]
            if np.max(np.abs(y)) > 0:
                y = y / np.max(np.abs(y))
                
            # Hard safety sweep: convert any accidental NaN or Inf values to clean zeros
            return np.nan_to_num(y)
    
    def extract_mel_spectrogram(self, y):
        """
        Extracts spatial/timbral features using a Mel-Spectrogram.
        This provides the CNN with a visual texture of the song's energy.
        """
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length, n_mels=self.n_mels
        )
        # Convert to log scale (decibels) to match human hearing perception
        return librosa.power_to_db(mel_spec, ref=np.max)

        
    def extract_hilbert_envelope(self, y, low_cutoff=20, high_cutoff=150, target_rate=None):
        """
        Applies a bandpass filter to isolate the sub-bass/bass driving rhythms,
        then uses a Hilbert Transform to project the signal into a complex Hilbert Space.

        target_rate: czestotliwosc probkowania zwracanej obwiedni (Hz). Domyslnie
        tempo ramek spektrogramu (sr / hop_length, ~43 Hz). Do siatki beatow
        i izochronii uzywane jest 1000 Hz (rozdzielczosc 1 ms).
        """
        nyquist = 0.5 * self.sr
        low = low_cutoff / nyquist
        high = high_cutoff / nyquist
        # Second-order sections: forma (b, a) jest numerycznie niestabilna przy tak
        # niskich czestotliwosciach granicznych (20/11025) i dawala NaN -> same zera.
        sos = signal.butter(4, [low, high], btype='band', output='sos')

        # Filter the raw audio signal
        filtered_bass = signal.sosfiltfilt(sos, y)

        # Numerical protection step: ensure the filter operation didn't produce Inf or NaN
        filtered_bass = np.nan_to_num(filtered_bass)

        # Compute the analytic signal via the Hilbert Transform
        # (FFT o "szybkiej" dlugosci, potem przyciecie - dla dlugich utworow wielokrotnie szybciej)
        from scipy.fft import next_fast_len
        n = len(filtered_bass)
        analytic_signal = signal.hilbert(filtered_bass, N=next_fast_len(n))[:n]

        # Extract the instantaneous amplitude envelope (magnitude vector in Hilbert space)
        amplitude_envelope = np.abs(analytic_signal)
        amplitude_envelope = np.nan_to_num(amplitude_envelope)

        # Downsample the envelope to match the timing framework of our Mel-spectrogram
        downsampled_envelope = librosa.resample(
            amplitude_envelope,
            orig_sr=self.sr,
            target_sr=target_rate or self.sr / self.hop_length
        )
        
        # Final pass safety array cleanup to ensure librosa validation always passes
        return np.nan_to_num(downsampled_envelope)


    def process_track(self, file_path):
        """
        Orchestrates the pipeline, generating the feature matrices 
        ready to be passed to your neural network.
        """
        print(f"[DSP] Processing track: {file_path}")
        y = self.load_audio(file_path)
        
        mel_features = self.extract_mel_spectrogram(y)
        hilbert_envelope = self.extract_hilbert_envelope(y)
        
        print(f"[DSP] Features extracted successfully.")
        print(f" -> Mel Spectrogram Shape: {mel_features.shape}")
        print(f" -> Hilbert Envelope Shape: {hilbert_envelope.shape}")
        
        return {
            "mel_spectrogram": mel_features,
            "hilbert_envelope": hilbert_envelope
        }

if __name__ == "__main__":
    import os

    # 1. Instantiate the processor engine
    processor = AudioNeuralProcessor()
    
    # 2. Define the path to your newly downloaded WAV file
    # Adjust the filename below if you named it something else!
    track_name = "Dreams On Wax Records - Erykah Badu (Raphael Scemama Edit) -DOW FREE SERIES 008-.wav"
    audio_path = os.path.join("data", "raw_audio", track_name)
    
    # 3. Check if the file is in the right place before processing
    if not os.path.exists(audio_path):
        print(f"\n[ERROR] Could not find your audio file at: {audio_path}")
        print("Please make sure your file is placed inside data/raw_audio/ and the name matches exactly.")
    else:
        # 4. Run the full data extraction pipeline
        try:
            features = processor.process_track(audio_path)
            
            print("\n" + "="*40)
            print(" SUCCESSFUL HILBERT BIOMETRIC READOUT")
            print("="*40)
            print(f"Mel Spectrogram Matrix Shape: {features['mel_spectrogram'].shape}")
            print(f" -> (This matrix represents {features['mel_spectrogram'].shape[0]} distinct frequency layers over time)")
            print(f"Hilbert Bass Envelope Vector Shape: {features['hilbert_envelope'].shape}")
            print(" -> (This continuous wave tracks the exact rhythm driving neural entrainment)")
            print("="*40)
            
        except Exception as e:
            print(f"\n[ERROR] Something went wrong during processing: {str(e)}")


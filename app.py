from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware



app = FastAPI()

# Enable CORS (needed for frontend later)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"message": "Backend is running!"}

@app.post("/upload")
async def upload_audio(file: UploadFile = File(...)):
    # Read file contents
    contents = await file.read()

    # Just return the file size to test uploading works
    return {
        "filename": file.filename,
        "size_bytes": len(contents),
        "message": "File uploaded successfully!"
    }

from scipy.signal import butter, filtfilt
import numpy as np
import librosa
import io

# Load audio file into numpy array
def load_audio(contents):
    data, sr = librosa.load(io.BytesIO(contents), sr=None)
    return data, sr

# Create Butterworth low-pass filter
def lowpass_filter(data, sr, cutoff):
    nyq = 0.5 * sr
    normal_cutoff = cutoff / nyq

    # 5th order Butterworth filter
    b, a = butter(5, normal_cutoff, btype='low', analog=False)
    filtered = filtfilt(b, a, data)

    return filtered


from fastapi.responses import FileResponse
import soundfile as sf
import numpy as np
import io
import tempfile

@app.post("/filter/lowpass")
async def apply_lowpass(file: UploadFile = File(...), cutoff: float = 3000):

    contents = await file.read()
    
    # Step 1: Load audio
    data, sr = load_audio(contents)

    # Step 2: Apply low-pass filter
    filtered = lowpass_filter(data, sr, cutoff)

    # Step 3: Save filtered audio to a temporary WAV file
    temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    sf.write(temp_audio.name, filtered, sr)

    # Step 4: Return filtered audio as file (for playback)
    return FileResponse(
        temp_audio.name,
        media_type="audio/wav",
        filename="filtered.wav"
    )


@app.post("/fft")
async def compute_fft(file: UploadFile = File(...)):
    contents = await file.read()

    # Load audio into numpy array
    data, sr = load_audio(contents)

    # Compute FFT
    fft_values = np.abs(np.fft.rfft(data))
    freqs = np.fft.rfftfreq(len(data), d=1/sr)

    # Return JSON (only first few data points for speed)
    return {
        "sample_rate": sr,
        "frequencies": freqs[:5000].tolist(),  # first 5k frequencies
        "magnitudes": fft_values[:5000].tolist(),
        "message": "FFT computed successfully!"
    }

@app.post("/spectrogram")
async def generate_spectrogram(file: UploadFile = File(...)):
    contents = await file.read()

    # Load audio
    data, sr = load_audio(contents)

    # Compute STFT (Short-Time Fourier Transform)
    stft_result = librosa.stft(data, n_fft=1024, hop_length=512)

    # Convert complex STFT to magnitude (intensity)
    spectrogram = np.abs(stft_result)

    # Reduce size for fast UI plotting (optional)
    spectrogram_small = spectrogram[:, :150].tolist()

    return {
        "sample_rate": sr,
        "spectrogram": spectrogram_small,
        "message": "Spectrogram generated successfully!"
    }

from fastapi import UploadFile, File

@app.post("/waveform")
async def get_waveform(file: UploadFile = File(...)):
    contents = await file.read()

    # Load audio (same helper you already have)
    data, sr = load_audio(contents)

    return {
        "sample_rate": sr,
        "waveform": data[:10000].tolist()  # limit for plotting
    }

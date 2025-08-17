// Simple WAV recorder using WebAudio (no external libs)
let audioContext;
let mediaStream;
let processor;
let recording = false;

// PCM buffers
let leftChannel = [];
let recordingLength = 0;
let sampleRate = 16000; // target

// ---------- Microphone Recording ----------
async function startRecording() {
  if (recording) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate });
    mediaStream = audioContext.createMediaStreamSource(stream);

    // Use ScriptProcessor for broad browser support
    const bufferSize = 4096;
    processor = audioContext.createScriptProcessor(bufferSize, 1, 1);
    mediaStream.connect(processor);
    processor.connect(audioContext.destination);

    leftChannel = [];
    recordingLength = 0;
    recording = true;

    processor.onaudioprocess = function (e) {
      if (!recording) return;
      const input = e.inputBuffer.getChannelData(0);
      leftChannel.push(new Float32Array(input));
      recordingLength += input.length;
    };

    document.getElementById("status").textContent = "Recording...";
  } catch (err) {
    console.error(err);
    alert("Microphone access failed: " + err.message);
  }
}

function stopRecording() {
  if (!recording) return;
  recording = false;

  // Merge buffers
  const buffer = mergeBuffers(leftChannel, recordingLength);

  // Encode to WAV (16-bit PCM, mono, sampleRate)
  const wavBlob = encodeWAV(buffer, sampleRate);

  // Stop nodes
  try { processor.disconnect(); } catch (e) {}
  try { mediaStream.disconnect(); } catch (e) {}
  try { audioContext.close(); } catch (e) {}

  // Send to server
  uploadAudio(wavBlob);
  document.getElementById("status").textContent = "Processing...";
}

// ---------- Utility Functions ----------
function mergeBuffers(channelBuffer, recordingLength) {
  const result = new Float32Array(recordingLength);
  let offset = 0;
  for (let i = 0; i < channelBuffer.length; i++) {
    result.set(channelBuffer[i], offset);
    offset += channelBuffer[i].length;
  }
  return result;
}

function floatTo16BitPCM(input) {
  const output = new DataView(new ArrayBuffer(input.length * 2));
  let offset = 0;
  for (let i = 0; i < input.length; i++, offset += 2) {
    let s = Math.max(-1, Math.min(1, input[i]));
    output.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return output;
}

function writeString(view, offset, string) {
  for (let i = 0; i < string.length; i++) {
    view.setUint8(offset + i, string.charCodeAt(i));
  }
}

function encodeWAV(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  writeString(view, 0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(view, 8, "WAVE");
  writeString(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(view, 36, "data");
  view.setUint32(40, samples.length * 2, true);

  const pcm = floatTo16BitPCM(samples);
  const wavBuffer = new Uint8Array(buffer);
  wavBuffer.set(new Uint8Array(pcm.buffer), 44);

  return new Blob([view, pcm], { type: "audio/wav" });
}

// ---------- Upload Functions ----------
async function uploadAudio(blob) {
  const formData = new FormData();
  formData.append("audio", blob, "recording.wav");

  try {
    const res = await fetch("/predict", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (data.ok) {
      document.getElementById("result").textContent =
        data.label + " (Probability: " + data.probability + "%)";
      document.getElementById("status").textContent = "Done.";
    } else {
      document.getElementById("result").textContent = "Error: " + data.error;
      document.getElementById("status").textContent = "Failed.";
    }
  } catch (err) {
    document.getElementById("result").textContent = "Network error: " + err.message;
    document.getElementById("status").textContent = "Failed.";
  }
}

async function uploadFile(file) {
  const formData = new FormData();
  formData.append("audio", file);

  try {
    const res = await fetch("/predict", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (data.ok) {
      document.getElementById("result").textContent =
        data.label + " (Probability: " + data.probability + "%)";
      document.getElementById("status").textContent = "Done.";
    } else {
      document.getElementById("result").textContent = "Error: " + data.error;
      document.getElementById("status").textContent = "Failed.";
    }
  } catch (err) {
    document.getElementById("result").textContent = "Network error: " + err.message;
    document.getElementById("status").textContent = "Failed.";
  }
}

// ---------- Event Listeners ----------
window.addEventListener("DOMContentLoaded", () => {
  const startBtn = document.getElementById("startBtn");
  const stopBtn = document.getElementById("stopBtn");
  const uploadBtn = document.getElementById("uploadBtn");
  const fileInput = document.getElementById("fileInput");

  startBtn.addEventListener("click", startRecording);
  stopBtn.addEventListener("click", stopRecording);

  uploadBtn.addEventListener("click", () => {
    if (!fileInput.files.length) {
      alert("Please choose a WAV file first.");
      return;
    }
    uploadFile(fileInput.files[0]);
    document.getElementById("status").textContent = "Processing...";
  });
});

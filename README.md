# Speaker Verification Using Deep Learning-Based Acoustic Embeddings

A deep learning–based speaker verification system that determines whether a given speech signal belongs to a claimed speaker by learning discriminative acoustic embeddings from speech data.

---

## 📌 Project Overview

Speaker verification is a biometric authentication task that focuses on identifying **speaker-specific characteristics** from voice signals, rather than recognizing spoken content. With the increasing use of voice-enabled systems in applications such as mobile banking, call centers, smart assistants, and remote access control, secure and reliable speaker verification has become essential.

This project presents an **end-to-end text-independent speaker verification pipeline** using deep learning techniques. Multiple neural architectures are implemented and compared, including **CNN, LSTM, and SincNet**, to evaluate their effectiveness in learning speaker-discriminative representations.

The system performs speaker verification using **acoustic embeddings** and similarity-based decision making, and is evaluated using standard biometric performance metrics.

---

## 🎯 Objectives

- Design a complete speaker verification pipeline
- Learn speaker-discriminative acoustic embeddings
- Compare different deep learning architectures for speaker verification
- Evaluate system performance using standard metrics such as FAR, FRR, and EER
- Analyze the effectiveness of raw waveform modeling versus spectral features

---

## 🧠 System Architecture

The proposed system follows a modular end-to-end pipeline:

1. Speech data collection  
2. Audio preprocessing  
3. Feature extraction or raw waveform modeling  
4. Speaker embedding generation  
5. Enrollment of speaker templates  
6. Verification using similarity scoring  
7. Performance evaluation  

The modular design allows fair comparison of different neural network models within the same framework.

---

## 📊 Dataset Description

- Speaker-wise organized audio recordings
- Multiple utterances per speaker
- Variability in pitch, accent, speaking rate, and pronunciation
- Audio format: `.wav`
- Data split into:
  - **Enrollment set** (for speaker template creation)
  - **Test set** (for verification)

All recordings are resampled to a uniform sampling rate to ensure consistency.

---

## 🔧 Audio Preprocessing

To improve robustness and reduce noise-related effects, the following preprocessing steps are applied:

- Resampling to a fixed sampling rate  
- Silence trimming to remove non-informative segments  
- Amplitude normalization to reduce channel variability  

These steps enhance signal quality and improve model convergence.

---

## 🎼 Feature Representation

### Time–Frequency Features (CNN & LSTM)
- Short-Time Fourier Transform (STFT)
- Mel-scaled spectral features
- Frame-based segmentation with overlapping windows
- Mean and variance normalization

These features capture speaker-dependent attributes such as vocal tract characteristics and pitch-related information.

### Raw Waveform Modeling (SincNet)
- Direct processing of raw audio waveforms
- Learnable band-pass filters using sinc functions
- Improved interpretability and frequency selectivity
- Fewer parameters and better generalization

---

## 🤖 Deep Learning Models Used

- **Convolutional Neural Network (CNN)**  
  Captures local spectral patterns and speaker-specific frequency characteristics.

- **Long Short-Term Memory (LSTM)**  
  Models long-term temporal dependencies across speech frames.

- **SincNet**  
  Learns parametrized band-pass filters directly from raw waveforms, enabling superior speaker discrimination.

---

## 🔐 Enrollment and Verification

- Multiple utterances per speaker are used during enrollment
- Embeddings are averaged to create a speaker template
- Verification is performed using **cosine similarity**
- A predefined threshold determines acceptance or rejection of a claimed identity

---

## 📈 Performance Metrics

System performance is evaluated using:

- **False Acceptance Rate (FAR)**  
- **False Rejection Rate (FRR)**  
- **Equal Error Rate (EER)**  

Lower EER values indicate better overall system performance.

---

## 🧪 Experimental Results

| Model   | FAR  | FRR  | EER  |
|--------|------|------|------|
| CNN    | 0.32 | 0.40 | 0.36 |
| LSTM  | 0.35 | 0.60 | 0.47 |
| SincNet | 0.38 | 0.40 | 0.39 |

**Observation:**  
SincNet demonstrates superior speaker discrimination due to its raw waveform modeling capability. CNN provides stable performance, while LSTM shows higher rejection rates under limited training data.

---

## 🛠️ Tools & Technologies

- Python  
- PyTorch / TensorFlow (deep learning models)  
- Librosa (audio processing)  
- NumPy & Pandas  
- Matplotlib / Seaborn (visualization)  
- Jupyter Notebook  

---

## 📂 Project Structure

Speaker-Verification/
│
├── data/ # Audio datasets
├── preprocessing/ # Audio preprocessing scripts
├── models/ # CNN, LSTM, and SincNet models
├── notebooks/ # Experiments and analysis
├── reports/ # Project report (PDF)
└── README.md


---

## ⚠️ Limitations

- Limited dataset size affects generalization
- Performance may degrade under noisy or mismatched recording conditions
- Channel variability can influence similarity scores

---

## 🔮 Future Scope

- Training on larger and more diverse datasets
- Data augmentation for improved robustness
- Transformer-based speaker models
- Adaptive thresholding and score normalization
- Real-world deployment and evaluation

---

## 👥 Contributors

- **Priyanshu Singh**  
- Kriti Anand Singh  
- Nitish Kumar Bind  

Department of Computer Science and Engineering  
Dr. Shyama Prasad Mukherjee International Institute of Information Technology, Naya Raipur

---

## 📄 Acknowledgment

We thank the Department of Computer Science and Engineering for providing guidance and resources throughout this project.

---

## 📚 References

- Dehak et al., *Front-End Factor Analysis for Speaker Verification*  
- Ravanelli & Bengio, *Speaker Recognition from Raw Waveform with SincNet*  
- Snyder et al., *X-Vectors: Robust DNN Embeddings for Speaker Recognition*
"# speaker-verification-deep-learning" 
"# speaker-verification-deep-learning" 
"# speaker-verification-deep-learning" 

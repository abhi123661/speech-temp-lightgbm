# Speech Impairment Detection (LightGBM + Flask)

## Quick start
1. Place your trained model at `models/lightgbm_model.pkl`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   python app.py
   ```
4. Open http://localhost:5000 and use the mic or upload a WAV file.

## Notes
- Feature extraction matches your training: 13 MFCCs @16kHz with mean+std (26 features total).
- If your model was trained on different preprocessing, update `utils/extract_mfcc.py` to match.
- You can edit the reading prompts in `app.py` (PROMPTS list).

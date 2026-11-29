# Improving Action Detection Accuracy (Current: 0.79 @ 150 epochs)

## 1. Diagnose Before Optimizing

Before changing anything, find out **where** the 21% error is coming from — the fix is different depending on the answer.

```python
from sklearn.metrics import classification_report
print(classification_report(ytrue, yhat, target_names=actions))
```

- **One action consistently confused with another** → likely a data/feature problem (the two signs look too similar in your keypoint representation, or you don't have enough examples of one).
- **Errors spread evenly across all classes** → likely a capacity/training problem (model isn't learning enough, or overfitting).
- **High train accuracy, lower test accuracy** → overfitting. Small dataset is the main suspect.
- **Train and test accuracy both mediocre** → underfitting, or the input data itself is noisy/low quality.

Run this check first — it should guide which section below you spend time on.

---

## 2. Data — Usually the Highest-Leverage Fix

With `no_sequences = 30` per action, you likely have ~28-30 usable sequences per class after filtering incomplete folders. That is a **very** small dataset for an LSTM.

| Problem | Fix |
|---|---|
| Too few sequences | Increase `no_sequences` to 80-100+ per action |
| Low variation | Re-record across different lighting, backgrounds, distances from camera, and if possible different people performing the same sign |
| No negative class | Add an explicit "idle" or "no action" class — right now the model is forced to pick one of your 3 actions even when nothing is happening, which hurts real-world usability even if it doesn't show up in `accuracy_score` |
| Noisy frames | Sequences where MediaPipe failed to detect hands/pose (all-zero keypoints) silently degrade quality — filter these out before training |

**Practical check** — count how many of your saved `.npy` frames are all-zero (a full miss):

```python
zero_frames = 0
total_frames = 0
for action in actions:
    for seq in os.listdir(os.path.join(DATA_PATH, action)):
        for frame_num in range(sequence_length):
            path = os.path.join(DATA_PATH, action, seq, f"{frame_num}.npy")
            if os.path.exists(path):
                arr = np.load(path)
                total_frames += 1
                if np.all(arr == 0):
                    zero_frames += 1
print(f"{zero_frames}/{total_frames} frames had no detection at all")
```

If this number is high, your webcam framing, lighting, or the `min_detection_confidence` setting in `HolisticLandmarkerOptions` is the real bottleneck — no amount of architecture tuning fixes bad input.

---

## 3. Regularization — Fight Overfitting on a Small Dataset

Your current architecture has no dropout and trains for 2000 epochs on ~85-90 total sequences (30 × 3 actions minus the 5% test split). This is a strong overfitting setup.

```python
from tensorflow.keras.layers import Dropout

model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30,1692)))
model.add(Dropout(0.3))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(Dropout(0.3))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))
```

Start with `Dropout(0.3)`; if you still see a large train/test accuracy gap, try `0.4-0.5`.

---

## 4. Stop Training at the Right Point, Not a Fixed Epoch Count

150 epochs (or 2000, in your original code) is an arbitrary number. Use `EarlyStopping` so training stops when it's no longer helping:

```python
from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor='loss',
    patience=30,
    restore_best_weights=True
)

model.fit(
    X_train, y_train,
    epochs=2000,
    callbacks=[tb_callback, early_stop]
)
```

`restore_best_weights=True` is important — it rolls back to the epoch with the best loss rather than keeping whatever the last epoch happened to be.

If you have enough data, monitor `val_loss` instead of `loss` (requires passing `validation_data=(X_test, y_test)` to `fit`), which is a more honest signal than training loss alone.

---

## 5. Try Bidirectional LSTM

Already covered separately, but worth restating here as a lever: a `Bidirectional` wrapper lets each LSTM layer see the whole 30-frame window (past and future) rather than only past frames, which often helps with short, well-defined gesture boundaries like `hello` / `thanks` / `iloveyou`.

```python
from tensorflow.keras.layers import Bidirectional

model = Sequential()
model.add(Bidirectional(LSTM(64, return_sequences=True, activation='relu'), input_shape=(30,1692)))
model.add(Bidirectional(LSTM(128, return_sequences=True, activation='relu')))
model.add(Bidirectional(LSTM(64, return_sequences=False, activation='relu')))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))
```

Combine this with dropout — bidirectional layers roughly double parameter count, which increases overfitting risk on a small dataset.

---

## 6. Feature Engineering — Reduce Noise in the Input

Right now `extract_keypoints` concatenates pose (132) + face (1434) + left hand (63) + right hand (63) = 1692 values per frame.

- **Face landmarks (1434 of 1692 values, ~85% of your input) are almost certainly not useful for hand-sign detection** and add a large amount of noise and dimensionality for a 3-class LSTM trained on ~90 sequences. Consider dropping them entirely:

```python
def extract_keypoints(results):
    pose = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks]).flatten() if results.pose_landmarks else np.zeros(33*4)
    lh = np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, lh, rh])
```

This drops `input_shape` from `(30, 1692)` to `(30, 258)` — a much more learnable problem for a small dataset, and faster to train. If you do this, you must **re-collect keypoints from your existing videos or re-record**, since the saved `.npy` files were saved with the old feature layout.

- **Normalize relative to a stable reference point** (e.g. subtract the shoulder-midpoint or pose landmark 0 from every other landmark) so the model learns gesture *shape* rather than absolute position in the frame. This makes the model robust to where you stand relative to the camera.

---

## 7. Smoothing/Thresholding Logic (Doesn't Affect `accuracy_score`, But Affects Real Usability)

Your real-time loop already does majority-vote smoothing (`np.unique(predictions[-10:])[0]==np.argmax(res)`) and a confidence `threshold = 0.5`. Two tuning knobs worth experimenting with once offline accuracy improves:

- Raise `threshold` to `0.7-0.8` to reduce false positives from an untrained/idle state.
- Increase the smoothing window from 10 to ~15-20 frames if predictions flicker between two classes.

---

## 8. Suggested Order of Operations

1. Run the diagnostic classification report (Section 1) to find out what's actually wrong.
2. Check for zero-detection frames (Section 2) — fix data collection quality first if this is high.
3. Drop face landmarks from `extract_keypoints` (Section 6) and re-collect/retrain — likely the single biggest accuracy improvement for the least effort.
4. Add Dropout + EarlyStopping (Sections 3-4) to stabilize training.
5. Only after 1-4, try Bidirectional LSTM (Section 5) if you still want more headroom.
6. Increase dataset size (Section 2) if you plateau below your target accuracy.

Steps 3-4 alone are likely to move the needle more than epoch count or architecture depth at this dataset size.

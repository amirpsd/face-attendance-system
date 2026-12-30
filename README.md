# Face Recognition System with Automatic Entry/Exit Logging (Python)

Opens a camera (webcam, video file or IP camera), recognizes enrolled people by their faces and automatically logs
**Entry** and **Exit** to the Excel file `attendance.xlsx` (no database is used).
Works at an office door and at a **parking gate**, where the driver sits behind the windshield and the face is
often only partly visible (steering wheel, hand, glare, dark car interior, small face at a distance).

## Installation
Python 3.8+ is required. No new libraries: everything runs on OpenCV.
```
pip install -r requirements.txt
```
The AI models live in `models/`; missing ones are downloaded automatically (about 190 MB, resumable).

## Usage
```
# 1) Enroll each person with the webcam: press SPACE, then slowly turn your head a little
python main.py enroll --id 40112345 --name "Ali Rezaei"
#    or from a folder of photos (5-10 clear photos, exactly one person per photo)
python main.py enroll --id 40112345 --name "Ali Rezaei" --images C:\photos\ali
#    optional, recommended for parking: add samples taken in the car, at the gate camera
python main.py enroll --id 40112345 --add --source 1

# 2) Run
python main.py run                                   # office door, webcam 0, entry/exit alternate
python main.py run --source rtsp://user:pass@192.168.1.20/stream --gate entry --roi 400,150,600,400
python main.py run --source gate_test.mp4            # a recorded video
python main.py run --fast                            # lighter models for a slow computer

# Other commands
python main.py list
python main.py reindex          # rebuild embeddings after changing the model (uses the saved enrollment photos)
python main.py delete --id 40112345
```

### Parking options
| Option | Meaning |
|---|---|
| `--source` | camera number, video file, or stream URL (`rtsp://`, `http://`). Network cameras always give the newest frame (no growing lag). |
| `--gate entry` / `--gate exit` | this camera watches only the entry lane / only the exit lane. `auto` (default) alternates Entry/Exit per person (one camera for both). Two copies of the program (entry camera + exit camera) can safely write the same Excel file. |
| `--roi x,y,w,h` | the area where drivers' faces appear (the driver window at the barrier). It is searched at full resolution, so small faces are found. Strongly recommended for parking. |
| `--no-window` | run without the video window |

## What was changed for accuracy and for drivers
1. **Better models.** Detection: **SCRFD** (InsightFace) instead of YuNet; it finds small, tilted and half-hidden faces
   and works near the frame's own resolution (a driver a few meters away is not shrunk away). Recognition:
   **ArcFace R50** (512-d, trained on 600k identities) instead of SFace (128-d). Both still run on OpenCV DNN.
   The old models remain selectable in `config.py`.
2. **Image enhancement** (`enhance.py`): if no face is found, the frame is retried after CLAHE + automatic gamma
   (dark car interior, backlight, windshield haze); dark / low-contrast face crops are enhanced too. Grayscale / IR
   cameras are supported. The embedding is averaged with the mirrored face (flip test-time augmentation).
3. **Quality score per frame** (`face_engine.face_quality`): detector confidence, face size, sharpness, exposure and
   head yaw. Useless frames are dropped; good frames count more.
4. **Multi-frame passages** (`passage.py`): the same face is followed from frame to frame (a *track*). The
   embeddings of the usable frames are fused, weighted by quality. A face half-hidden in one frame is usually a bit
   more visible in the next, and independent noise averages out, so the fused result is far more reliable than any
   single frame. A track survives a few frames without a detection (wheel / hand / glare briefly hides the face).
5. **Three outcomes instead of two.** *known* (logged as entry/exit), *needs review* (looks like an enrolled person
   but not certain) and *unknown*. Only *known* is ever logged as attendance. Review / unknown passages are written to
   a new **Review** sheet with a photo in `review/<date>/`, for the guard to check. Thresholds are per model in
   `config.THRESHOLDS`.
6. **Safer matching**: the best person must beat the second-best by a margin; embeddings of different models are
   never compared; enrollment photos are kept in `data/faces/<id>/` so `reindex` can rebuild everything for a new
   model.

## Entry/exit logic
- `--gate auto`: a person's first recognition of the day = **Entry**, the next = **Exit**, and so on. A new day
  always starts with an Entry. `--gate entry` / `--gate exit`: always that kind.
- A person is logged once per passage. After a record, the person must really leave the view (missing from the
  frames for at least 2 seconds) before the next record is possible; a slow frame rate does not count as leaving.
- Minimum time between two records of the same person: **20 seconds**.
- If `attendance.xlsx` is open in Excel, events are queued and retried every 3 seconds; at the end they go to
  `unsaved_events_*.csv`. Saving is atomic.

## Excel output
- **Log**: ID, name, Gregorian date, Jalali date, time, type (Entry/Exit), similarity.
- **Summary**: per person per day: first entry, last exit, total time present, status.
- **Review** (new): date, time, status (Needs review / Unknown), best guess ID and name, similarity, frames used,
  reason, photo file, and an empty "Checked by" column. Older Excel files get this sheet automatically.

## Accuracy
`benchmark/run_benchmark.py` measures it on LFW with simulated car conditions (steering wheel + hand over the lower
face, windshield glare and haze, darkness, a small face in a 1280x720 frame, and all of them together; "car, 5
frames fused" is what the program does at the gate):
```
pip install scikit-learn
python benchmark/run_benchmark.py --pairs 300 --workers 3
```
It prints, for each condition, the share of genuine pairs accepted when only 1 in 1000 strangers would pass.

## Upgrading from the previous version
People enrolled with the old version only have SFace data and no saved photos. Enroll them again once:
```
python main.py enroll --id 40112345 --name "Ali Rezaei" --replace
```
`python main.py list` shows which models each person has. The old data is kept, not deleted.

## Files
| File | Purpose |
|---|---|
| `main.py` | enroll / run / reindex / list / delete commands and the camera loop |
| `face_engine.py` | SCRFD / YuNet detection, ArcFace / SFace embeddings, quality score (OpenCV DNN) |
| `enhance.py` | enhancement for dark, hazy and IR images |
| `passage.py` | face tracks, multi-frame fusion, known / review / unknown decision |
| `people_store.py` | enrolled people (JSON, per model) and enrollment photos |
| `attendance.py` | entry/exit logic, gates, protection against wrong records |
| `excel_log.py` | Excel Log / Summary / Review sheets, file lock for two cameras |
| `jalali.py` | Gregorian to Jalali date conversion |
| `config.py` | all settings (models, thresholds, timings, camera) |
| `test_project.py`, `test_parking.py` | 49 automated tests: `python -m unittest test_project test_parking` |
| `benchmark/` | accuracy benchmark with simulated car conditions |

## Limitations
- **No liveness detection**: a printed photo or a phone screen may be accepted.
- At night a normal camera sees almost nothing through a windshield: use an IR camera with IR light at the gate.
  Strong sun reflection on the windshield can hide the face completely; a polarizing filter on the camera helps.
- Faces hidden by sunglasses + mask, or a driver looking far to the side for the whole passage, end up in
  *needs review*, not as attendance.
- License plates are not read (that needs a separate model for Iranian plates).
- The InsightFace models (SCRFD, ArcFace) are free for research and non-commercial use; for commercial use, use the
  old models (`config.py`) or obtain a license.
- Only English text is drawn on the video (OpenCV has no Persian font); full names go to Excel.

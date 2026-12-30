# Filuta AI KeyFramer

Web application for loading videos, segmenting them into frames, and preparing them for keyframe analysis.

## Key Dependencies

- [NiceGUI](https://nicegui.io/)
- [NumPy](https://numpy.org/)
- [OpenCV Python](https://pypi.org/project/opencv-python/#description) wrapping [OpenCV](https://opencv.org/)
- [PyTubeFix](https://pytubefix.readthedocs.io/en/latest/)

## Optional Dependencies

- [FFmpeg](https://ffmpeg.org/) for faster segmentation. When `ffmpeg` is installed and available on your `PATH`, KeyFramer prefers the `ffmpeg` segmentation pipeline automatically and falls back to OpenCV if it is unavailable.

## Installation

### Windows

Run:

```powershell
.\install.bat
```

This will:

- recreate the `VENV` virtual environment
- use the highest installed Python 3.13+ found by the Windows `py` launcher
- install the Python dependencies from `requirements.txt`

### Linux

Run:

```bash
./install.sh
```

The Linux installer uses the first `python3.13+` interpreter it finds on your `PATH`.

## Beginning A Session

### Windows

You can activate the virtual environment manually with:

```powershell
.\VENV\Scripts\Activate.ps1
```

### Linux

```bash
source VENV/bin/activate
```

You know the virtual environment is active when `(VENV)` appears in your prompt.

## Performance Notes

- Segmentation writes both full-size `-video.jpg` frames and smaller `640x360` `-analysis.jpg` frames. Keyframe analysis uses the `-analysis.jpg` copies when available for faster processing while keeping the original full-size frames for other workflows.
- When `ffmpeg` is available, KeyFramer now prefers a direct `ffmpeg` segmentation path that writes the final JPG outputs itself and falls back to the OpenCV pipeline automatically if `ffmpeg` is unavailable or fails.
- In the Segment step, `Reuse existing segmentation if present` only reuses a segmented directory when the saved metadata still matches the current source file and segmentation frequency.
- Segmentation also skips rewriting frame outputs that already exist, which helps with reruns and partial resumes.
- `Evaluate sequential differences` uses parallel CPU workers. In the Keyframing step, `Pair Workers` controls how many CPU processes compare adjacent frame pairs, and `Batch Size` controls how many comparisons each worker handles at a time.
- Those two settings are auto-filled based on your CPU count and the selected directory's frame count, but you can still override them manually at any time.
- Paired-difference and threshold keyframe outputs now use metadata fingerprints, so unchanged frame sets can reuse cached results instantly while stale caches are invalidated automatically.
- Long-running actions support cancellation: `Segment Media`, `Evaluate sequential differences`, and `Create Keyframes` each show a `Cancel` button while processing is active.
- After `Create Keyframes`, the app reports how many keyframes were selected out of the total segmented frames, along with the percentage of the directory that was chosen as keyframes.

## Usage

### Windows

Recommended:

```powershell
.\run.bat
```

This activates `VENV` and runs `app.py` from the project root.

You can also run it manually:

KeyFramer requires Python 3.13 or newer and will exit immediately with a clear error if started on an older interpreter.

```powershell
.\VENV\Scripts\activate.bat
python app.py
```

### Linux

Recommended:

```bash
./run.sh
```

This activates `VENV` and runs `app.py` from the project root.

KeyFramer requires Python 3.13 or newer and will exit immediately with a clear error if started on an older interpreter.

```bash
python app.py
```

After startup, open [http://localhost:8080](http://localhost:8080).

## File Locations

- `Load mp4 video from local directory` looks for `.mp4`, `.mkv`, and `.webm` files in the project root.
- Uploaded files are also saved into the project root before processing.
- Segmented frames are written under `./library/<video-name>/`.
- Each segmented directory also includes `segmentation_metadata.json`, which records the source name, segmentation frequency, frame count, and the method used (`ffmpeg`, `opencv`, or `reuse`).
- Processed source videos are moved into `./sources/` after segmentation completes.

For this repository, the project root is the folder containing `app.py`, `install.bat`, `install.sh`, `run.bat`, and `run.sh`.

## Keyframe Data Format

Keyframe analysis is stored as plain text Python tuple lists inside each segmented video folder under `./library/<video-name>/`.

### Sequential similarity file

File name:

```text
./library/<video-name>/<video-name>_paired_key_frames.txt
```

Contents:

```python
[
    ('frame_a_path', 'frame_b_path', similarity_score),
    ...
]
```

Each tuple contains:

- the first frame path
- the next sequential frame path
- the SSIM similarity score between them

Higher similarity scores mean the frames are more alike.

### Threshold keyframe file

File name:

```text
./library/<video-name>/<video-name>_threshold_key_frames.txt
```

Contents:

```python
[
    (start_index, next_index, frame_a_path, frame_b_path, similarity_score),
    ...
]
```

Each tuple contains:

- `start_index`: index of the current frame in the sorted JPG list
- `next_index`: index of the next frame chosen as a key transition
- `frame_a_path`: starting frame path
- `frame_b_path`: next selected frame path
- `similarity_score`: SSIM score that crossed the threshold rule

The app currently treats a lower score as a stronger visual change. In practice, entries in the threshold file represent jumps to the next frame whose similarity dropped below the chosen threshold.

### Frame file naming

Segmented frame images are saved as JPEGs like:

```text
0-00-12.30-video.jpg
0-00-12.30-analysis.jpg
```

`-video.jpg` keeps the full-size frame for downstream use. `-analysis.jpg` stores a 640x360 analysis copy used for sequential-difference and keyframe processing. The timestamp encodes the approximate time in `hours-minutes-seconds.hundredths` form.

### Cache metadata files

KeyFramer also writes JSON metadata files alongside the text outputs:

```text
./library/<video-name>/segmentation_metadata.json
./library/<video-name>/<video-name>_paired_key_frames.meta.json
./library/<video-name>/<video-name>_threshold_key_frames.meta.json
```

These metadata files store the information KeyFramer uses to decide whether it can safely reuse existing segmentation, paired-difference, and threshold-keyframe outputs.

### Reading the files yourself

The paired and threshold data files are not JSON. They are written using Python's `str(...)` representation of lists and tuples, so the safest way to load them in Python is with `ast.literal_eval(...)`.

Example:

```python
import ast
from pathlib import Path

paired = ast.literal_eval(Path('./library/Witcher-99/Witcher-99_paired_key_frames.txt').read_text())
threshold = ast.literal_eval(Path('./library/Witcher-99/Witcher-99_threshold_key_frames.txt').read_text())
```
## Notes

- YouTube retrieval downloads the video stream only.
- The app serves its UI on port `8080` by default.

## Support

Contact Michael Youngblood <michael@filuta.ai>

## Roadmap

Always improving...

## Contributing

If you have direct access to this repository, feel free to make modifications and add yourself as an author below. If you break it, you must fix it. If you do not have direct access, please make the changes and submit a merge request through the repository system.

## Authors And Acknowledgment

G. Michael Youngblood, [Filuta AI, Inc](https://filuta.ai).

## Funding

<p>
  <img src="assets/funding/twist-logo.png" alt="TWIST programme" height="64">
  &nbsp;&nbsp;&nbsp;
  <img src="assets/funding/mpo-logo.png" alt="Ministry of Industry and Trade of the Czech Republic" height="72">
</p>

KeyFramer was released as a standalone tool within project No. FY01010074 "Self-Service AI Planning Agents", implemented with financial support from the state budget of the Czech Republic through the Ministry of Industry and Trade under the TWIST programme. It builds on an earlier Filuta AI research tool that predates the project.

KeyFramer byl vydán jako samostatný nástroj v rámci projektu č. FY01010074 „Samoobslužní AI plánovací agenti“, který je realizován za finanční podpory z prostředků státního rozpočtu prostřednictvím Ministerstva průmyslu a obchodu v programu TWIST. Navazuje na dřívější výzkumný nástroj Filuta AI z doby před zahájením projektu.

The project is carried out by Filuta AI CZ s.r.o. (beneficiary) and Charles University, Faculty of Mathematics and Physics (participant).

## License

Filuta AI KeyFramer  
Copyright 2026 Filuta AI, Inc. and Filuta AI CZ s.r.o.  
[MIT License](https://opensource.org/license/mit)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files, to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Disclaimers

This is research code. It will be messy and buggy. If you feel that you need to complain, stop, just fix it or live with it.


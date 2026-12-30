# Part of Filuta AI KeyFramer
# Created by G. Michael Youngblood, Ph.D.
# This application is a tool for processing video input and generating keyframes.
#
# ©2026 Copyright Filuta AI, Inc. and Filuta AI CZ s.r.o. All rights reserved.
# Released within project No. FY01010074 (TWIST programme), see "Funding" in README.md.
# Distributed under the MIT License. See LICENSE file in the project root for full license information.

import json
import os
import shutil
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import timedelta
from pathlib import Path

import cv2
from pytubefix import YouTube
from pytubefix.cli import on_progress

FULL_FRAME_SIZE = (1920, 1080)
ANALYSIS_FRAME_SIZE = (640, 360)
FULL_FRAME_JPEG_PARAMS = [int(cv2.IMWRITE_JPEG_QUALITY), 100]
ANALYSIS_FRAME_JPEG_PARAMS = [int(cv2.IMWRITE_JPEG_QUALITY), 90]
MAX_SEGMENT_WRITE_WORKERS = 4
HARDWARE_ACCEL_OPTIONS = ['cuda', 'd3d11va', 'dxva2', 'qsv']
SEGMENT_METADATA_FILENAME = 'segmentation_metadata.json'


class JobCancelledError(RuntimeError):
    """Raised when a segmentation task is cancelled from the UI."""

    pass


class YouTubeVideoRetrieval:
    """Handle video acquisition and segmentation, preferring ffmpeg when available."""
    def __init__(self):
        self.video_filename = ''

    def load_video(self, url, new_name, progress_callback=None):
        """Download a YouTube video and forward byte-level progress to the UI."""
        yt_string = url.split('=', 1)[-1]

        print(f'Looking for {url}\n')

        # pytubefix already knows the download totals, so we reuse that signal for the UI progress bar.
        def progress_hook(stream, chunk, bytes_remaining):
            on_progress(stream, chunk, bytes_remaining)
            if progress_callback is None:
                return

            total_bytes = stream.filesize or stream.filesize_approx or 0
            downloaded_bytes = max(total_bytes - bytes_remaining, 0)
            progress_callback(downloaded_bytes, total_bytes)

        yt = YouTube(url, on_progress_callback=progress_hook)

        def get_resolution(stream):
            return int(stream.resolution[:-1])

        video_streams = [stream for stream in yt.fmt_streams if stream.type == 'video' and stream.resolution]
        bounded_streams = [stream for stream in video_streams if get_resolution(stream) <= 1080]
        stream_pool = bounded_streams or video_streams
        if not stream_pool:
            raise RuntimeError('No downloadable video streams were found for this YouTube URL.')

        stream = max(stream_pool, key=get_resolution)
        print(stream)

        total_bytes = stream.filesize or stream.filesize_approx or 0
        if progress_callback is not None and total_bytes:
            progress_callback(0, total_bytes)

        self.video_filename = f'{new_name}.mp4' if new_name else f'{yt_string}.mp4'
        stream.download('./', self.video_filename)

        if progress_callback is not None and total_bytes:
            progress_callback(total_bytes, total_bytes)

        print('Video loaded and converted.\n')
        return self.video_filename, ''

    def load_local_video(self, input_source):
        self.video_filename = input_source

    def get_segment_output_directory(self, video_filename=None):
        target_filename = video_filename or self.video_filename
        if not target_filename:
            return None
        return Path('library') / Path(target_filename).stem

    def get_segmentation_metadata_path(self, output_directory):
        return Path(output_directory) / SEGMENT_METADATA_FILENAME

    def read_segmentation_metadata(self, output_directory):
        metadata_path = self.get_segmentation_metadata_path(output_directory)
        if not metadata_path.is_file():
            return None
        try:
            return json.loads(metadata_path.read_text(encoding='utf-8'))
        except Exception:
            return None

    def write_segmentation_metadata(self, output_directory, metadata):
        metadata_path = self.get_segmentation_metadata_path(output_directory)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    def get_existing_segmentation_info(self, video_filename=None):
        """Inspect an output directory and return enough data to decide if it can be reused."""
        output_directory = self.get_segment_output_directory(video_filename)
        if output_directory is None or not output_directory.is_dir():
            return None

        full_frames = sorted(output_directory.glob('*-video.jpg'))
        analysis_frames = sorted(output_directory.glob('*-analysis.jpg'))
        if not full_frames:
            return None

        metadata = self.read_segmentation_metadata(output_directory)
        return {
            'directory': output_directory,
            'full_frame_count': len(full_frames),
            'analysis_frame_count': len(analysis_frames),
            'has_analysis_frames': len(analysis_frames) == len(full_frames),
            'metadata': metadata,
        }

    def _ensure_not_cancelled(self, cancel_event):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError('Operation cancelled.')

    def get_ffmpeg_path(self):
        return shutil.which('ffmpeg')

    def prepare_output_directory(self, video_filename):
        filename, _ = os.path.splitext(video_filename)

        if not os.path.isdir('library'):
            os.mkdir('library/')

        output_directory = os.path.join('library', filename)
        if not os.path.isdir(output_directory):
            os.mkdir(output_directory)
        return output_directory

    def segment_video(self, video_freq, progress_callback=None, cancel_event=None, reuse_existing=False):
        """Segment a video, reusing cached outputs when their metadata still matches."""
        self._ensure_not_cancelled(cancel_event)
        existing = self.get_existing_segmentation_info(self.video_filename)
        existing_metadata = existing.get('metadata') if existing else None
        if (
            reuse_existing
            and existing is not None
            and existing['has_analysis_frames']
            and existing_metadata is not None
            and existing_metadata.get('video_freq') == video_freq
            and existing_metadata.get('source_name') == Path(self.video_filename).name
            and existing_metadata.get('frame_count') == existing['full_frame_count']
        ):
            if progress_callback is not None:
                progress_callback(existing['full_frame_count'], existing['full_frame_count'])
            return {
                'frame_count': existing['full_frame_count'],
                'reused': True,
                'directory': existing['directory'].name,
                'has_analysis_frames': existing['has_analysis_frames'],
                'method': 'reuse',
            }

        ffmpeg_path = self.get_ffmpeg_path()
        # ffmpeg is much faster when available, but OpenCV remains the safe fallback path.
        if ffmpeg_path:
            try:
                frames = self.chop_video_ffmpeg(
                    ffmpeg_path,
                    self.video_filename,
                    video_freq,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                )
                method = 'ffmpeg'
            except Exception as exc:
                print(f'ffmpeg segmentation failed, falling back to OpenCV: {exc}')
                frames = self.chop_video(self.video_filename, video_freq, progress_callback=progress_callback, cancel_event=cancel_event)
                method = 'opencv'
        else:
            frames = self.chop_video(self.video_filename, video_freq, progress_callback=progress_callback, cancel_event=cancel_event)
            method = 'opencv'

        time.sleep(1)
        self._ensure_not_cancelled(cancel_event)

        if not os.path.isdir('sources'):
            os.mkdir('sources')

        if os.path.isfile(self.video_filename):
            shutil.move(self.video_filename, 'sources/' + self.video_filename)

        output_directory = self.prepare_output_directory(self.video_filename)
        self.write_segmentation_metadata(
            output_directory,
            {
                'source_name': Path(self.video_filename).name,
                'video_freq': video_freq,
                'frame_count': frames,
                'method': method,
                'full_frame_size': list(FULL_FRAME_SIZE),
                'analysis_frame_size': list(ANALYSIS_FRAME_SIZE),
            },
        )

        print(f'Segmenting media completed via {method}.')
        return {
            'frame_count': frames,
            'reused': False,
            'directory': Path(self.video_filename).stem,
            'has_analysis_frames': True,
            'method': method,
        }

    def format_timedelta(self, td):
        result = str(td)

        try:
            result, ms = result.split('.')
        except ValueError:
            return result.replace(':', '-') + '.00'

        ms = round(int(ms) / 1e4)
        return f"{result}.{ms:02}".replace(':', '-')

    def estimate_selected_frame_count(self, fps, total_frames, video_freq):
        """Estimate how many frames will be emitted so progress bars can have a realistic total."""
        saving_frames_per_second = min(fps, video_freq)
        frame_interval = max(int(round(fps / saving_frames_per_second)), 1)
        return max((total_frames + frame_interval - 1) // frame_interval, 1), frame_interval

    def get_video_metadata(self, video_filename):
        capture = cv2.VideoCapture(video_filename)
        if not capture.isOpened():
            raise RuntimeError(f'Unable to open video file: {video_filename}')

        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            capture.release()

        if not fps or fps <= 0:
            raise RuntimeError(f'Unable to determine FPS for {video_filename}')

        return fps, total_frames

    def write_segment_frames(self, frame, output_directory, frame_duration_formatted):
        """OpenCV fallback path: write both frame sizes for one timestamp."""
        full_frame_filename = os.path.join(output_directory, f'{frame_duration_formatted}-video.jpg')
        analysis_frame_filename = os.path.join(output_directory, f'{frame_duration_formatted}-analysis.jpg')

        # Reruns can skip already-written frame pairs instead of encoding them again.
        if os.path.isfile(full_frame_filename) and os.path.isfile(analysis_frame_filename):
            return False

        if (frame.shape[1], frame.shape[0]) == FULL_FRAME_SIZE:
            full_size_frame = frame
        else:
            full_size_frame = cv2.resize(frame, FULL_FRAME_SIZE, interpolation=cv2.INTER_AREA)

        analysis_frame = cv2.resize(frame, ANALYSIS_FRAME_SIZE, interpolation=cv2.INTER_AREA)

        if not cv2.imwrite(full_frame_filename, full_size_frame, FULL_FRAME_JPEG_PARAMS):
            raise RuntimeError(f'Unable to write frame: {full_frame_filename}')
        if not cv2.imwrite(analysis_frame_filename, analysis_frame, ANALYSIS_FRAME_JPEG_PARAMS):
            raise RuntimeError(f'Unable to write analysis frame: {analysis_frame_filename}')
        return True

    def submit_frame_write(self, executor, active_futures, frame, output_directory, frame_duration_formatted):
        future = executor.submit(self.write_segment_frames, frame.copy(), output_directory, frame_duration_formatted)
        active_futures[future] = frame_duration_formatted

    def wait_for_frame_writes(self, active_futures, cancel_event, block=False):
        if not active_futures:
            return 0

        timeout = None if block else 0.01
        done, _ = wait(active_futures, return_when=FIRST_COMPLETED, timeout=timeout)
        completed = 0
        for future in done:
            active_futures.pop(future, None)
            self._ensure_not_cancelled(cancel_event)
            if future.result():
                completed += 1
        return completed

    def get_ffmpeg_hwaccel_args(self, ffmpeg_path):
        """Try a short list of hardware decoders and keep the first one ffmpeg accepts."""
        for hwaccel in HARDWARE_ACCEL_OPTIONS:
            command = [
                ffmpeg_path,
                '-hide_banner',
                '-loglevel', 'error',
                '-hwaccel', hwaccel,
                '-f', 'lavfi',
                '-i', 'color=size=16x16:rate=1:color=black',
                '-frames:v', '1',
                '-f', 'null',
                '-',
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode == 0:
                return ['-hwaccel', hwaccel]
        return []

    def run_ffmpeg_command(self, command, total_work, progress_callback=None, cancel_event=None):
        """Run ffmpeg and translate its progress output into the app's progress model."""
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        progress_value = 0
        try:
            while True:
                self._ensure_not_cancelled(cancel_event)
                line = process.stdout.readline() if process.stdout else ''
                if not line:
                    if process.poll() is not None:
                        break
                    time.sleep(0.05)
                    continue

                line = line.strip()
                # ffmpeg reports progress as encoded media time, which is a good ETA signal here.
                if line.startswith('out_time_ms='):
                    out_time_ms = int(line.split('=', 1)[1] or 0)
                    progress_value = min(out_time_ms / 1_000_000.0, float(total_work))
                    if progress_callback is not None:
                        progress_callback(progress_value, total_work)
                elif line.startswith('progress=') and line.endswith('end'):
                    if progress_callback is not None:
                        progress_callback(total_work, total_work)
                    break

            stderr_output = process.stderr.read() if process.stderr else ''
        except JobCancelledError:
            process.kill()
            process.wait()
            raise

        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(stderr_output.strip() or f'ffmpeg command failed with exit code {return_code}.')

    def clear_temp_ffmpeg_outputs(self, output_directory):
        """Remove any leftover temporary ffmpeg files before starting a new direct-output run."""
        for temp_file in Path(output_directory).glob('seg_*.jpg'):
            temp_file.unlink(missing_ok=True)

    def chop_video_ffmpeg(self, ffmpeg_path, video_filename, video_freq, progress_callback=None, cancel_event=None):
        """Direct ffmpeg path: decode once, split into two outputs, then rename to timestamped files."""
        print(f'Chopping video in file {video_filename} at {video_freq} Hz with ffmpeg\n')
        fps, total_frames = self.get_video_metadata(video_filename)
        estimated_selected_count, frame_interval = self.estimate_selected_frame_count(fps, total_frames, video_freq)
        duration_seconds = total_frames / fps if fps else 0.0
        total_work = max(duration_seconds, 0.001)
        if progress_callback is not None:
            progress_callback(0, total_work)

        output_directory = self.prepare_output_directory(video_filename)
        self.clear_temp_ffmpeg_outputs(output_directory)
        hwaccel_args = self.get_ffmpeg_hwaccel_args(ffmpeg_path)

        full_pattern = os.path.join(output_directory, 'seg_%08d.jpg')
        analysis_pattern = os.path.join(output_directory, 'seg_analysis_%08d.jpg')
        # split keeps ffmpeg on a single decode pass while producing both output resolutions.
        filter_graph = (
            f'[0:v]fps={video_freq},split=2[full][analysis];'
            f'[full]scale={FULL_FRAME_SIZE[0]}:{FULL_FRAME_SIZE[1]}:flags=lanczos[fullout];'
            f'[analysis]scale={ANALYSIS_FRAME_SIZE[0]}:{ANALYSIS_FRAME_SIZE[1]}:flags=lanczos[analysisout]'
        )
        command = [
            ffmpeg_path,
            '-hide_banner',
            '-loglevel', 'error',
            '-progress', 'pipe:1',
            '-nostats',
            *hwaccel_args,
            '-i', video_filename,
            '-filter_complex', filter_graph,
            '-map', '[fullout]',
            '-q:v:0', '1',
            '-vsync', 'vfr',
            full_pattern,
            '-map', '[analysisout]',
            '-q:v:1', '3',
            '-vsync', 'vfr',
            analysis_pattern,
            '-y',
        ]
        self.run_ffmpeg_command(command, total_work, progress_callback=progress_callback, cancel_event=cancel_event)

        # ffmpeg uses sequential numbers in filenames, so we rename them into the timestamp format the app expects.
        full_count = 0
        for temp_file in sorted(Path(output_directory).glob('seg_*.jpg')):
            if temp_file.name.startswith('seg_analysis_'):
                continue
            index_text = temp_file.stem.split('_')[-1]
            frame_number = max(int(index_text) - 1, 0)
            timestamp = self.format_timedelta(timedelta(seconds=frame_number * frame_interval / fps))
            target_path = temp_file.with_name(f'{timestamp}-video.jpg')
            if target_path.exists():
                temp_file.unlink()
            else:
                temp_file.replace(target_path)
            full_count += 1

        analysis_count = 0
        for temp_file in sorted(Path(output_directory).glob('seg_analysis_*.jpg')):
            index_text = temp_file.stem.split('_')[-1]
            frame_number = max(int(index_text) - 1, 0)
            timestamp = self.format_timedelta(timedelta(seconds=frame_number * frame_interval / fps))
            target_path = temp_file.with_name(f'{timestamp}-analysis.jpg')
            if target_path.exists():
                temp_file.unlink()
            else:
                temp_file.replace(target_path)
            analysis_count += 1

        if full_count == 0 or analysis_count == 0:
            raise RuntimeError('ffmpeg did not produce the expected output frames.')

        if progress_callback is not None:
            progress_callback(total_work, total_work)

        return min(full_count, analysis_count, estimated_selected_count)

    def chop_video(self, video_filename, video_freq, progress_callback=None, cancel_event=None):
        """Fallback OpenCV path used when ffmpeg is unavailable or fails."""
        print(f'Chopping video in file {video_filename} at {video_freq} Hz\n')

        capture = cv2.VideoCapture(video_filename)
        if not capture.isOpened():
            raise RuntimeError(f'Unable to open video file: {video_filename}')

        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0:
                raise RuntimeError(f'Unable to determine FPS for {video_filename}')

            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            estimated_selected_count, frame_interval = self.estimate_selected_frame_count(fps, total_frames, video_freq)
            total_work = total_frames + estimated_selected_count
            if progress_callback is not None:
                progress_callback(0, total_work)

            output_directory = self.prepare_output_directory(video_filename)
            frame_counter = 0
            frame_index = 0
            completed_writes = 0
            max_workers = min(MAX_SEGMENT_WRITE_WORKERS, os.cpu_count() or 1)
            executor = ThreadPoolExecutor(max_workers=max_workers)
            active_futures = {}

            try:
                while True:
                    self._ensure_not_cancelled(cancel_event)
                    success, frame = capture.read()
                    if not success:
                        break

                    if frame_index % frame_interval == 0:
                        current_duration = frame_index / fps
                        frame_duration_formatted = self.format_timedelta(timedelta(seconds=current_duration))
                        self.submit_frame_write(executor, active_futures, frame, output_directory, frame_duration_formatted)
                        frame_counter += 1

                        if len(active_futures) >= max_workers:
                            completed_writes += self.wait_for_frame_writes(active_futures, cancel_event)

                    frame_index += 1
                    if progress_callback is not None and (frame_index % 15 == 0 or (total_frames and frame_index >= total_frames)):
                        progress_callback(min(frame_index, total_frames) + completed_writes, total_work)

                while active_futures:
                    completed_writes += self.wait_for_frame_writes(active_futures, cancel_event, block=True)
                    if progress_callback is not None:
                        progress_callback(min(frame_index, total_frames) + completed_writes, total_work)
            except Exception:
                executor.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                executor.shutdown(wait=True)

            if progress_callback is not None:
                progress_callback(total_work, total_work)

            if frame_counter == 0:
                raise RuntimeError(f'No frames were extracted from {video_filename}')

            print('Chopping video complete.')
            return frame_counter
        finally:
            capture.release()

# Part of Filuta AI KeyFramer
# Created by G. Michael Youngblood, Ph.D.
# This application is a tool for processing video input and generating keyframes.
#
# ©2026 Copyright Filuta AI, Inc. and Filuta AI CZ s.r.o. All rights reserved.
# Released within project No. FY01010074 (TWIST programme), see "Funding" in README.md.
# Distributed under the MIT License. See LICENSE file in the project root for full license information.

from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path
import ast
import hashlib
import json
import os

import cv2
from skimage.metrics import structural_similarity as ssim

ANALYSIS_SUFFIX = '-analysis.jpg'
DEFAULT_MAX_PAIR_WORKERS = 4
DEFAULT_PAIR_BATCH_SIZE = 32
MAX_THRESHOLD_STEP = 16
HIGH_SIMILARITY_MARGIN = 0.08
PAIRED_METADATA_SUFFIX = '_paired_key_frames.meta.json'
THRESHOLD_METADATA_SUFFIX = '_threshold_key_frames.meta.json'


class JobCancelledError(RuntimeError):
    """Raised when a long-running keyframing task is cancelled from the UI."""

    pass


def auto_tune_parallel_settings(frame_count=0):
    """Pick conservative default worker settings based on directory size."""
    cpu_count = os.cpu_count() or 1
    workers = max(1, min(cpu_count - 1 if cpu_count > 2 else 1, 8))

    if frame_count >= 1200:
        batch_size = 96
    elif frame_count >= 600:
        batch_size = 64
    elif frame_count >= 240:
        batch_size = 48
    else:
        batch_size = 32

    return workers, batch_size


def _load_grayscale_image(image_path):
    """Read a frame as grayscale because SSIM only needs intensity data here."""
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f'Unable to read image: {image_path}')
    return image


def _score_pair_batch(pair_batch):
    """Score one batch of adjacent image pairs inside a worker process."""
    results = []
    previous_path = None
    previous_image = None

    for pair_index, left_path, right_path in pair_batch:
        if previous_path == left_path and previous_image is not None:
            left_image = previous_image
        else:
            left_image = _load_grayscale_image(left_path)

        right_image = _load_grayscale_image(right_path)
        score, _ = ssim(left_image, right_image, full=True)
        results.append((pair_index, left_path, right_path, float(score)))
        previous_path = right_path
        previous_image = right_image

    return results


class Keyframer:
    """Load segmented frames and generate reusable keyframing artifacts."""

    def __init__(self, selected_directory, max_pair_workers=DEFAULT_MAX_PAIR_WORKERS, pair_batch_size=DEFAULT_PAIR_BATCH_SIZE):
        self.selected_directory = selected_directory
        self.directory = Path(f'./library/{selected_directory}/')
        self.analysis_files = sorted(self.directory.glob(f'*{ANALYSIS_SUFFIX}'))
        self.sorted_files = self.analysis_files or sorted(self.directory.glob('*.jpg'))
        self.grayscale_cache = {}
        self.max_pair_workers = max(1, int(max_pair_workers))
        self.pair_batch_size = max(1, int(pair_batch_size))

    def get_total_frames(self):
        return len(self.sorted_files)

    def _ensure_not_cancelled(self, cancel_event):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError('Operation cancelled.')

    def get_paired_output_path(self):
        return self.directory / f'{self.selected_directory}_paired_key_frames.txt'

    def get_paired_metadata_path(self):
        return self.directory / f'{self.selected_directory}{PAIRED_METADATA_SUFFIX}'

    def get_threshold_output_path(self):
        return self.directory / f'{self.selected_directory}_threshold_key_frames.txt'

    def get_threshold_metadata_path(self):
        return self.directory / f'{self.selected_directory}{THRESHOLD_METADATA_SUFFIX}'

    def get_frame_fingerprint(self):
        """Fingerprint the current frame set so stale cache files can be rejected safely."""
        digest = hashlib.sha256()
        digest.update(str(len(self.sorted_files)).encode('utf-8'))
        for image_path in self.sorted_files:
            stat = image_path.stat()
            digest.update(image_path.name.encode('utf-8'))
            digest.update(str(stat.st_size).encode('utf-8'))
            digest.update(str(stat.st_mtime_ns).encode('utf-8'))
        return digest.hexdigest()

    def write_metadata(self, metadata_path, metadata):
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    def read_metadata(self, metadata_path):
        if not metadata_path.is_file():
            return None
        try:
            return json.loads(metadata_path.read_text(encoding='utf-8'))
        except Exception:
            return None

    def read_literal_list(self, data_path):
        if not data_path.is_file():
            return None
        try:
            return ast.literal_eval(data_path.read_text(encoding='utf-8'))
        except Exception:
            return None

    def load_cached_paired_results(self):
        """Reuse paired-difference results only when the directory contents still match."""
        output_path = self.get_paired_output_path()
        metadata_path = self.get_paired_metadata_path()
        metadata = self.read_metadata(metadata_path)
        if metadata is None:
            return None

        expected = {
            'frame_fingerprint': self.get_frame_fingerprint(),
            'frame_count': len(self.sorted_files),
            'pair_batch_size': self.pair_batch_size,
        }
        if any(metadata.get(key) != value for key, value in expected.items()):
            return None

        return self.read_literal_list(output_path)

    def load_cached_threshold_results(self, threshold):
        """Reuse threshold results only when both frames and threshold still match."""
        output_path = self.get_threshold_output_path()
        metadata_path = self.get_threshold_metadata_path()
        metadata = self.read_metadata(metadata_path)
        if metadata is None:
            return None

        expected = {
            'frame_fingerprint': self.get_frame_fingerprint(),
            'frame_count': len(self.sorted_files),
            'threshold': round(float(threshold), 5),
        }
        if any(metadata.get(key) != value for key, value in expected.items()):
            return None

        return self.read_literal_list(output_path)

    def keyframe_paired(self, progress_callback=None, cancel_event=None):
        """Compare each adjacent frame pair and cache the similarity results."""
        print('Evaluating sequential image pairs...')
        self._ensure_not_cancelled(cancel_event)

        cached_results = self.load_cached_paired_results()
        total_pairs = max(len(self.sorted_files) - 1, 0)
        if cached_results is not None:
            if progress_callback is not None:
                progress_callback(total_pairs, total_pairs)
            print('...using cached paired results.')
            return cached_results

        if progress_callback is not None:
            progress_callback(0, total_pairs)

        sim_scores = []
        if total_pairs > 0:
            pair_paths = [
                (index, str(self.sorted_files[index]), str(self.sorted_files[index + 1]))
                for index in range(total_pairs)
            ]
            batches = [pair_paths[index:index + self.pair_batch_size] for index in range(0, total_pairs, self.pair_batch_size)]
            ordered_results = [None] * total_pairs
            completed_pairs = 0
            max_workers = min(self.max_pair_workers, os.cpu_count() or 1, len(batches))

            # Small directories are cheaper to process inline than to spin up worker processes.
            if max_workers <= 1:
                for batch in batches:
                    self._ensure_not_cancelled(cancel_event)
                    batch_results = _score_pair_batch(batch)
                    for pair_index, left_path, right_path, score in batch_results:
                        ordered_results[pair_index] = (left_path, right_path, score)
                    completed_pairs += len(batch_results)
                    if progress_callback is not None:
                        progress_callback(completed_pairs, total_pairs)
            else:
                executor = ProcessPoolExecutor(max_workers=max_workers)
                try:
                    pending_batches = iter(batches)
                    active_futures = {}

                    for _ in range(max_workers):
                        batch = next(pending_batches, None)
                        if batch is None:
                            break
                        future = executor.submit(_score_pair_batch, batch)
                        active_futures[future] = batch

                    # Submit only a few batches at a time so Windows process startup cost stays bounded.
                    while active_futures:
                        self._ensure_not_cancelled(cancel_event)
                        done, _ = wait(active_futures, return_when=FIRST_COMPLETED, timeout=0.2)
                        if not done:
                            continue

                        for future in done:
                            active_futures.pop(future, None)
                            batch_results = future.result()
                            for pair_index, left_path, right_path, score in batch_results:
                                ordered_results[pair_index] = (left_path, right_path, score)
                            completed_pairs += len(batch_results)
                            if progress_callback is not None:
                                progress_callback(completed_pairs, total_pairs)

                            next_batch = next(pending_batches, None)
                            if next_batch is not None:
                                next_future = executor.submit(_score_pair_batch, next_batch)
                                active_futures[next_future] = next_batch

                        self._ensure_not_cancelled(cancel_event)
                except JobCancelledError:
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise
                else:
                    executor.shutdown(wait=True)

            sim_scores = ordered_results

        self._ensure_not_cancelled(cancel_event)
        print('...writing output...')
        output_path = self.get_paired_output_path()
        output_path.write_text(str(sim_scores), encoding='utf-8')
        self.write_metadata(
            self.get_paired_metadata_path(),
            {
                'frame_fingerprint': self.get_frame_fingerprint(),
                'frame_count': len(self.sorted_files),
                'pair_batch_size': self.pair_batch_size,
                'selected_directory': self.selected_directory,
            },
        )

        print('...processing complete.')
        return sim_scores

    def keyframe_threshold(self, threshold=0.45, progress_callback=None, cancel_event=None):
        """Walk forward through the frames and keep jumps that cross the similarity threshold."""
        print(f'Evaluating based on threshold of {threshold} ...')
        self._ensure_not_cancelled(cancel_event)

        cached_results = self.load_cached_threshold_results(threshold)
        total_frames = max(len(self.sorted_files) - 1, 0)
        if cached_results is not None:
            if progress_callback is not None:
                progress_callback(total_frames, total_frames)
            print('...using cached threshold results.')
            return cached_results, self.get_threshold_output_path().name

        threshold_list = self.process_images(self.sorted_files, threshold, progress_callback=progress_callback, cancel_event=cancel_event)

        self._ensure_not_cancelled(cancel_event)
        print('...writing output...')
        output_path = self.get_threshold_output_path()
        output_path.write_text(str(threshold_list), encoding='utf-8')
        self.write_metadata(
            self.get_threshold_metadata_path(),
            {
                'frame_fingerprint': self.get_frame_fingerprint(),
                'frame_count': len(self.sorted_files),
                'threshold': round(float(threshold), 5),
                'selected_directory': self.selected_directory,
            },
        )

        print('...processing complete.')
        return threshold_list, output_path.name

    def load_grayscale(self, image_path):
        cache_key = str(image_path)
        cached_image = self.grayscale_cache.get(cache_key)
        if cached_image is not None:
            return cached_image

        image = _load_grayscale_image(cache_key)
        self.grayscale_cache[cache_key] = image
        return image

    def compare_images(self, image_a, image_b):
        score, _ = ssim(image_a, image_b, full=True)
        return float(score)

    def compare_from_index(self, start_image, images, candidate_index):
        candidate_path = images[candidate_index]
        candidate_image = self.load_grayscale(candidate_path)
        return str(candidate_path), self.compare_images(start_image, candidate_image)

    def process_images(self, images, threshold, progress_callback=None, cancel_event=None):
        """Repeatedly search for the next frame that is different enough to keep."""
        total_frames = max(len(images) - 1, 0)
        if progress_callback is not None:
            progress_callback(0, total_frames)

        index = 0
        index_list = []
        while index is not None and index < len(images):
            self._ensure_not_cancelled(cancel_event)
            new_index, item1, item2, score = self.find_next_image_above_threshold(images, index, threshold, cancel_event=cancel_event)
            if new_index is not None:
                index_list.append((index, new_index, item1, item2, score))
                if progress_callback is not None:
                    progress_callback(min(new_index, total_frames), total_frames)
            else:
                if progress_callback is not None:
                    progress_callback(total_frames, total_frames)
            index = new_index

        return index_list

    def find_next_image_above_threshold(self, images, start_index, threshold, cancel_event=None):
        """Use adaptive stepping to skip ahead quickly, then refine to the first matching frame."""
        start_path = images[start_index]
        start_image = self.load_grayscale(start_path)
        item1 = str(start_path)
        item2 = ''
        score = 0.0

        next_index = start_index + 1
        if next_index >= len(images):
            return None, item1, item2, float(score)

        last_good_index = start_index
        last_checked_index = start_index
        step = 1

        while next_index < len(images):
            self._ensure_not_cancelled(cancel_event)
            item2, score = self.compare_from_index(start_image, images, next_index)
            if score < threshold:
                refine_start = max(last_good_index + 1, start_index + 1)
                if refine_start == next_index:
                    return next_index, item1, item2, float(score)

                for refine_index in range(refine_start, next_index + 1):
                    self._ensure_not_cancelled(cancel_event)
                    refined_item2, refined_score = self.compare_from_index(start_image, images, refine_index)
                    if refined_score < threshold:
                        return refine_index, item1, refined_item2, float(refined_score)

                return next_index, item1, item2, float(score)

            last_good_index = next_index
            last_checked_index = next_index

            # When frames are still very similar, double the step size to avoid checking every image.
            if score > min(1.0, threshold + HIGH_SIMILARITY_MARGIN):
                step = min(step * 2, MAX_THRESHOLD_STEP)
            else:
                step = 1

            next_index = last_checked_index + step

        return None, item1, item2, float(score)

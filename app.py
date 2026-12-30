# Filuta AI KeyFramer
# Created by G. Michael Youngblood, Ph.D.
# This application is a tool for processing video input and generating keyframes.
#
# ©2026 Copyright Filuta AI, Inc. and Filuta AI CZ s.r.o. All rights reserved.
# Released within project No. FY01010074 (TWIST programme), see "Funding" in README.md.
# Distributed under the MIT License. See LICENSE file in the project root for full license information.

import sys

from nicegui import ui, app
from video_input_processing import VideoInputProcessing

# Keep the runtime requirement aligned with the installer scripts and dependency support.
MINIMUM_PYTHON = (3, 13)

if sys.version_info < MINIMUM_PYTHON:
    required = ".".join(str(part) for part in MINIMUM_PYTHON)
    current = ".".join(str(part) for part in sys.version_info[:3])
    raise RuntimeError(
        f"Filuta AI KeyFramer requires Python {required}+; current version is {current}. "
        "Recreate VENV with install.bat or run the app with Python 3.13 or newer."
    )

app.native.settings['ALLOW_DOWNLOADS'] = True

with ui.column():
    # VideoInputProcessing builds the full interactive workflow. This file only boots the app.
    ui.label('Filuta AI KeyFramer').classes('text-black-500 font-bold text-3xl')
    VideoInputProcessing()

ui.run(title='Filuta AI KeyFramer', favicon="🎞️", port=8080)

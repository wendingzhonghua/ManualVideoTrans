# ManualVideoTrans

Windows desktop application for manually translating English text in video frames.

## Features

- Side-by-side original and processed preview, playback controls, speed selection, and a zoomable timeline.
- Overlay text stays on one line at the estimated source-text size and color; long translations may extend beyond the box without being clipped. Move the box manually if needed. The blue outline is preview-only.
- Overlay backgrounds are repaired instead of covered with a solid fill. Choose nearby-frame inpainting or same-scene clean-frame reuse with inpainting fallback in Settings; leave a translation empty to repair the source text without adding replacement text.
- Frame OCR with excluded regions; manual boxes can be drawn when OCR misses text. A manual box also excludes its area from OCR, and deleting it restores recognition there.
- Source-text color and glyph height are estimated from the original frame. Font family is selected globally or per box because the source video does not contain font metadata.
- Time-ranged translation segments, editable boxes, and local project files (`.mvtproj`).
- Local glossary, automatic glossary priority, Baidu Translate and Alibaba Cloud Machine Translation.
- Baidu OCR results are combined into fewer requests (with large batches split safely); the minimum request interval is configurable in Settings and is at least 1 second. OCR and translation progress and rate-limit waits appear in the status bar.
- Manual Chinese entry without API credentials.
- MP4, MKV, or MOV export through the bundled FFmpeg, preserving source audio when present.
- Optional DirectML acceleration for OCR detection/classification/recognition, plus H.264 export through detected NVIDIA NVENC, Intel Quick Sync, or AMD AMF encoders. Both paths fall back to CPU if hardware is unavailable or fails.
- Configurable shortcuts are edited in Settings and apply immediately after saving.
- Move backward/forward through up to 100 project-edit history steps with the **后退** and **前进** buttons (`Ctrl+Z` and `Ctrl+Y` by default).
- File dialogs remember the last folders used for videos, projects, and exports.
- Local JSON settings with Windows DPAPI-encrypted API secrets.

Text boxes use fixed frame coordinates within their translation segment. The application does not track moving text; drag a box in the processed preview to reposition it when needed.

## Requirements

- Windows 10/11 (x64)
- No system Python is required: the repository uses a relocatable CPython 3.12 kept inside the project folder
- Internet access for the selected translation provider

The source download does not include the FFmpeg executable because it exceeds GitHub's 100 MB per-file limit. Select an FFmpeg executable in Settings to export video.

## Run from source

The source download includes a relocatable CPython 3.12 runtime and the pinned application dependencies. On Windows x64, run `启动.bat`; no separate Python installation or environment setup is needed. Video export requires an FFmpeg executable selected in Settings.

```powershell
.\启动.bat
```

If the bundled runtime is missing or damaged, restore it with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\环境配置.ps1
```

Run the same script with `-CheckOnly` to check the environment without changing it. Python 3.12 and the pinned dependencies are defined in that single script. Python 3.12 is required because `rapidocr-onnxruntime` does not support 3.13+. Internet access is needed only for environment restoration and online translation services.

## Translation setup

Open **Settings** and select a translation method:

- **Baidu Translate** shows the Baidu AppID and secret fields.
- **Alibaba Cloud Machine Translation** shows the AccessKey ID and AccessKey Secret fields.
- **Manual Chinese Entry** hides all credential fields and asks for a Chinese translation after OCR.

Use **Test Connection** after entering credentials to send the short text `test` to the selected service. A successful request confirms the credentials and network; the test translation may count toward the provider's usage. Settings are stored in the local `config.json`; API secrets are encrypted with Windows DPAPI and can only be decrypted by the same Windows user on this computer.

For Baidu, set the minimum request interval in Settings (default 1.05 seconds, minimum 1 second). Multiple detected text boxes are combined into one request where possible, reducing request frequency; very large batches are split automatically. The interval also applies to connection tests. Provider-side quotas and access limits can still cause error `54003`.

- Baidu: create a text-translation application and enter its App ID and secret.
- Alibaba Cloud: enable Machine Translation and enter an AccessKey ID and secret with the required service permissions. The SDK uses the `cn-hangzhou` region.

The glossary is local to this Windows user and can be copied or pasted as tab-separated text, one pair per line: `English<TAB>Chinese`. Editing a recognized box's translation adds its original English and correction once; existing terms are not duplicated. Exact glossary entries take precedence over machine translation. For longer text, matching glossary terms are protected and then restored after translation.

The bundled FFmpeg 7.1.1 build is GPL-licensed and includes GPL components such as libx264. See [vendor/ffmpeg/NOTICE.txt](vendor/ffmpeg/NOTICE.txt). Redistributing the executable requires meeting the applicable GPL source and notice requirements.

## Editing workflow

1. Open a video and seek to the frame where English text appears.
2. Optionally use **忽略区域选择** to draw areas ignored by OCR. Use **清除忽略选择** or **清除全部忽略** to remove manually selected ignored areas.
3. Select a provider in Settings and choose **开始翻译**. Detected text boxes appear in the processed preview.
4. Click a box in the processed preview to edit its text or font; the original background is repaired and the translation is drawn without a fill. Text color and size are estimated from the source and are not reduced to fit; move long translations manually. Draw a box on the original-video panel with **手动覆盖** if OCR missed it; its area is automatically ignored by OCR until that manual box is deleted.
5. Use **结束翻译** to close the current segment, or **结束并开始** to close it and begin a new OCR pass at the current playhead.
6. Save a project as `.mvtproj`, then choose MP4, MKV, or MOV when exporting.

In **Settings → 遮盖背景修复**, select **仅邻近修复** for local OpenCV inpainting, or **同场景干净帧优先，局部修复兜底** to reuse a nearby OCR-clear frame when the surrounding scene matches. If no clean, similar frame is found, the application falls back to local inpainting. Complex motion or changing objects can still leave visible artifacts; frame processing also makes export slower than a simple overlay.

The mouse modes can be reset with **鼠标** or `Esc`. Timeline controls sit beside the **时间轴** heading. Scrubbing coalesces rapid seek requests and applies the exact final position on release. During OCR/translation, project-editing buttons and canvases are disabled; playback, timeline seeking, and speed controls remain available. Timeline zoom can be changed with the slider or `Ctrl` + mouse wheel; use the mouse wheel to pan horizontally and the middle mouse button to drag the timeline.

## Segment behavior and portability

- A new segment can only be started after the current segment is ended. **结束并开始** closes the current segment and starts recognition at the current playhead.
- The start and end playhead positions define the segment interval regardless of which comes first. If a new segment overlaps older segments, it replaces their contents only during the overlap; older translations remain before and after that range. If both positions are identical, the app uses an approximately 40 ms interval.
- Backward/forward history restores project edits, but glossary terms learned during an edit remain in the user's local glossary.
- The source download includes Python and the runtime dependencies so the application can be started directly. The FFmpeg executable is excluded from the repository; configure an available copy in Settings before exporting videos.
- Videos and `.mvtproj` project files are separate from the application folder. A project stores the video path, so copy the video too; if that path no longer exists when opening a project, the app asks you to locate the video.
- Settings, API credentials, glossary, and translation cache are stored in `%LOCALAPPDATA%\ManualVideoTrans\ManualVideoTrans`, not in the project folder. API credentials use Windows DPAPI and cannot be transferred as-is to another computer/user; enter them again there. Export or copy the glossary as tab-separated text if it needs to be moved.

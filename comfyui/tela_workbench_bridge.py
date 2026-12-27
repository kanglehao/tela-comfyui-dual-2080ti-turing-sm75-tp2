# -*- coding: utf-8 -*-
"""Bridge MiniMax H3 Material Planner (H3 工作台) timeline plans to a local `tela serve`.

Keeps the full H3 workbench UI (timeline segments, per-segment reference images /
reference audios, segment prompts, presets) untouched. This node only consumes the
planner's lightweight JSON plan and drives `tela serve` over HTTP, returning merged
ComfyUI IMAGE / AUDIO tensors so downstream CreateVideo / SaveVideo nodes work
identically to the native workflow.

Single-file policy: per-run intermediates (segXX.mp4) live in a private temp dir
that is removed after a successful render; the only persistent deliverable is
the downstream SaveVideo output. The `merged_mp4_path` return slot is kept for
interface compatibility and returns "".

sm75 TP2 build: redundant temp-mux removed.
batch_dir/merged.mp4) was removed. It only served as an encapsulation check and
was deleted right after; SaveVideo already encodes the one real deliverable.
Skipping it saves ~10-25 s and ~1 GB RAM peak per job (see change note).
"""

import copy
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

FPS = 24
MAX_REF_IMAGES = 9
MAX_REF_AUDIOS = 9
DEFAULT_SERVER_URL = "http://127.0.0.1:8192"


def _http_json(url, method="GET", payload=None, timeout=60):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def _http_bytes(url, timeout=300):
    req = urllib.request.Request(url, headers={"Accept": "*/*"}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _file_to_data_uri(path, default_mime="application/octet-stream"):
    import base64
    import mimetypes

    mime = mimetypes.guess_type(path)[0] or default_mime
    with open(path, "rb") as f:
        raw = f.read()
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def _find_input_root():
    try:
        import folder_paths
        return folder_paths.get_input_directory()
    except Exception:
        return "./input"


def _resolve_input_path(rel):
    if not rel:
        return ""
    if os.path.isabs(rel) and os.path.isfile(rel):
        return rel
    cand = os.path.join(_find_input_root(), rel)
    if os.path.isfile(cand):
        return cand
    # ComfyUI input directory can differ from tela model root; try common shared root
    alt = os.path.join("./input", rel)
    if os.path.isfile(alt):
        return alt
    raise FileNotFoundError(f"Reference file not found under ComfyUI input dir: {rel}")


def _ordered_segment_assets(assets, requested_ids, limit):
    """Exact copy of TimelineDirector's per-segment ordering semantics."""
    by_id = {}
    for asset in assets or []:
        if isinstance(asset, dict) and asset.get("id") and asset.get("file"):
            by_id[str(asset["id"])] = asset
    ordered, seen = [], set()
    for value in requested_ids if isinstance(requested_ids, list) else []:
        aid = str(value)
        asset = by_id.get(aid)
        if asset is not None and aid not in seen:
            ordered.append(asset)
            seen.add(aid)
            if len(ordered) >= limit:
                break
    return ordered


def _audio_mode(asset):
    m = str(asset.get("audioMode") or "reference").strip().lower()
    return m if m in ("reference", "locked") else "reference"


def _aligned_h3_length(seconds):
    frames = max(5, int(round(float(seconds) * FPS)))
    while frames < 5 or (frames - 5) % 17 != 0:
        frames += 1
    return frames


def _extract_segments(plan):
    """Normalize Material Plan / Segment Plan into a list of render segments.

    Mirrors minimax_h3_finite_segments._prepare_timeline_segments geometry so
    startFrame/endFrame windows and overlap frames match the native sampler.
    """
    if not isinstance(plan, dict):
        raise ValueError("Bridge input plan must come from MiniMaxH3TimelinePlanner (dict expected)")
    if plan.get("type") == "minimax_h3_finite_segment_plan":
        out = []
        count = int(plan.get("segment_count") or 0)
        src = plan.get("source_plan") if isinstance(plan.get("source_plan"), dict) else plan
        lengths = plan.get("segment_lengths") or []
        overlaps = plan.get("segment_overlaps") or []
        sps = plan.get("segment_plans") or []
        for i in range(count):
            ov = int(overlaps[i]) if i < len(overlaps) else 0
            if i < len(lengths):
                length = int(lengths[i])
            elif i < len(sps) and isinstance(sps[i], dict):
                length = int(sps[i].get("length") or sps[i].get("length_frames") or 192)
            else:
                length = 192
            seg = _segment_from_plan_dict(src, str(plan["prompts"][i]), ov, length, i)
            out.append(seg)
        return out, plan.get("second_pass"), plan.get("second_pass_model"), plan.get("second_pass_high_steps")

    if plan.get("type") != "MINIMAX_H3_TIMELINE_PLAN" or not isinstance(plan.get("timeline"), dict):
        raise ValueError("Bridge input is not a valid MINIMAX_H3_TIMELINE_PLAN / Segment Plan")

    source = copy.deepcopy(plan)
    timeline = source["timeline"]
    if source.get("prompt_index") is not None:
        # Planner returned a single-segment Material Plan (prompt_index connected)
        sel = timeline.get("segmentConfig", {}).get("activeIndex", 0)
        _ = sel
    config = timeline.get("segmentConfig", {})
    segments = config.get("segments", []) or []
    count = int(config.get("count", 0) or 0)
    global_prompt = str(timeline.get("globalPrompt") or "").strip()
    second_pass = bool(timeline.get("secondPass"))
    second_model = str(timeline.get("secondPassModel") or "")
    second_steps = timeline.get("secondPassHighSteps")

    if count == 0 or not segments:
        prompt = global_prompt
        length = int(source.get("length") or _aligned_h3_length(source.get("generation_seconds") or 8))
        seg = _segment_from_plan_dict(source, prompt, 0, length)
        return [seg], second_pass, second_model, second_steps

    if config.get("mode") == "timeline":
        mode = "timeline"
    else:
        mode = config.get("mode") or "timeline"

    local_prompts = [str(s.get("prompt") or "").strip() for s in segments[:count]]
    if any(local_prompts):
        if not all(local_prompts):
            raise ValueError("Workbench is in segment-prompt mode; fill prompts for every segment or clear all segment prompts.")
        prompts = local_prompts
    else:
        if not global_prompt:
            raise ValueError("Workbench has neither segment prompts nor a Global Prompt.")
        prompts = [global_prompt] * count

    out = []
    prev_start = prev_end = 0
    for index in range(count):
        seg = segments[index]
        if mode == "timeline" and "startFrame" in seg and "endFrame" in seg and seg.get("startFrame") is not None:
            start, end = int(seg.get("startFrame", 0)), int(seg.get("endFrame", 5))
            length = end - start
        else:
            length = int(source.get("length") or _aligned_h3_length(source.get("generation_seconds") or 8))
            start = prev_end - (out[-1]["overlap"] if index else 0)
            end = start + length
        overlap = (prev_end - start) if index else 0
        overlap = max(0, overlap)
        out.append(_segment_from_plan_dict(source, prompts[index], overlap, length, index))
        prev_start, prev_end = start, end
    return out, second_pass, second_model, second_steps


def _segment_from_plan_dict(source, prompt, overlap, length, index=0):
    tl = copy.deepcopy(source["timeline"])
    cfg = tl.get("segmentConfig", {})
    segs = cfg.get("segments") or []
    img_ids, aud_ids = None, None
    if segs and 0 <= index < len(segs) and isinstance(segs[index], dict):
        img_ids = segs[index].get("images")
        aud_ids = segs[index].get("audios")
        if tl.get("segmentConfig", {}).get("mode") == "timeline":
            tl["selection"] = {
                "start": float(segs[index].get("startFrame", 0)) / FPS,
                "duration": float(length) / FPS,
            }
    # If planner already narrowed images/audios (Material Plan with prompt_index), keep them
    if img_ids is None:
        ordered_images = [a for a in (tl.get("images") or []) if isinstance(a, dict) and a.get("file")][:MAX_REF_IMAGES]
    else:
        ordered_images = _ordered_segment_assets(tl.get("images"), img_ids, MAX_REF_IMAGES)
    if aud_ids is None:
        ordered_audios = [a for a in (tl.get("audios") or []) if isinstance(a, dict) and a.get("file") and _audio_mode(a) != "locked"][:MAX_REF_AUDIOS]
    else:
        ordered_audios = [a for a in _ordered_segment_assets(tl.get("audios"), aud_ids, MAX_REF_AUDIOS) if _audio_mode(a) != "locked"]
    tl["segmentConfig"] = {"count": 0, "segments": []}
    return {
        "prompt": prompt,
        "length": int(length),
        "overlap": int(overlap),
        "images": ordered_images,
        "audios": ordered_audios,
        "width": int(source.get("width") or tl.get("width") or 800),
        "height": int(source.get("height") or tl.get("height") or 448),
        "video_audio": [a for a in (tl.get("videoClips") or []) if isinstance(a, dict)],
    }


def _decode_mp4_to_tensors(mp4_path):
    """Decode mp4 to (IMAGE [T,H,W,C] float32, AUDIO {'waveform': [1,C,S], 'sample_rate': sr})."""
    import numpy as np
    import torch

    abs_path = os.path.abspath(mp4_path)
    try:
        import av
        frames = []
        audio_chunks = []
        audio_sr = 32000
        with av.open(abs_path) as container:
            v_stream = container.streams.video[0] if container.streams.video else None
            a_stream = container.streams.audio[0] if container.streams.audio else None
            resampler = None
            if a_stream is not None:
                audio_sr = int(a_stream.rate or 32000)
                resampler = av.AudioResampler(format="fltp", layout="stereo", rate=audio_sr)
            streams = [s for s in (v_stream, a_stream) if s is not None]
            for packet in container.demux(streams):
                if v_stream is not None and packet.stream == v_stream:
                    for frame in packet.decode():
                        frames.append(frame.to_ndarray(format="rgb24"))
                elif a_stream is not None and packet.stream == a_stream:
                    for af in packet.decode():
                        for r in resampler.resample(af):
                            audio_chunks.append(r.to_ndarray())
        if not frames:
            raise RuntimeError("PyAV decoded 0 frames")
        images = torch.from_numpy(np.stack(frames, axis=0).astype(np.float32) / 255.0)
        if audio_chunks:
            wav = np.concatenate(audio_chunks, axis=-1).astype(np.float32)
            if wav.ndim == 1:
                wav = np.stack([wav, wav], axis=0)
            audio_out = {"waveform": torch.from_numpy(wav)[None, ...], "sample_rate": audio_sr}
        else:
            raise RuntimeError("no audio stream in mp4")
        return images, audio_out
    except Exception:
        pass

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", abs_path],
        capture_output=True, text=True, check=True,
    )
    w, h = [int(x) for x in probe.stdout.strip().splitlines()[0].split("x", 1)]
    vid_raw = subprocess.run(["ffmpeg", "-v", "error", "-i", abs_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
    fb = w * h * 3
    n = len(vid_raw) // fb
    images = torch.from_numpy(np.frombuffer(vid_raw[: n * fb], dtype=np.uint8).reshape(n, h, w, 3).copy().astype("float32") / 255.0)
    audio_sr = 32000
    aud = subprocess.run(["ffmpeg", "-v", "error", "-i", abs_path, "-f", "f32le", "-ar", str(audio_sr), "-ac", "2", "-"],
                         capture_output=True, check=False)
    if aud.returncode == 0 and aud.stdout:
        ns = len(aud.stdout) // 8
        inter = np.frombuffer(aud.stdout[: ns * 8], dtype=np.float32).reshape(ns, 2)
        audio_out = {"waveform": torch.from_numpy(inter.T.copy())[None, ...], "sample_rate": audio_sr}
    else:
        audio_out = {"waveform": torch.zeros((1, 2, int(n / FPS * audio_sr)), dtype=torch.float32), "sample_rate": audio_sr}
    return images, audio_out


def _trim_audio_dict(audio, start_sample, end_sample=None):
    import torch
    wav = audio["waveform"]
    if wav.ndim == 2:
        wav = wav[None, ...]
    s = max(0, int(start_sample))
    e = wav.shape[-1] if end_sample is None else min(int(end_sample), wav.shape[-1])
    if s >= e:
        return {"waveform": torch.zeros((1, wav.shape[1], 0), dtype=wav.dtype), "sample_rate": int(audio["sample_rate"])}
    return {"waveform": wav[..., s:e].contiguous(), "sample_rate": int(audio["sample_rate"])}


def _concat_audio(a_list, target_len=None):
    import torch
    non_empty = [a for a in a_list if a is not None and a["waveform"].shape[-1] > 0]
    if not non_empty:
        sr = a_list[0]["sample_rate"] if a_list else 32000
        n = int(target_len or sr)
        return {"waveform": torch.zeros((1, 2, n), dtype=torch.float32), "sample_rate": sr}
    sr = non_empty[0]["sample_rate"]
    # Trim/pad each to common stereo
    norm = []
    for a in non_empty:
        w = a["waveform"]
        if w.shape[1] == 1:
            w = torch.cat([w, w], dim=1)
        elif w.shape[1] > 2:
            w = w[:, :2]
        norm.append(w)
    cat = torch.cat(norm, dim=-1)
    if target_len is not None and target_len > 0:
        cur = cat.shape[-1]
        if cur > target_len:
            cat = cat[..., :target_len].contiguous()
        elif cur < target_len:
            pad = torch.zeros((1, cat.shape[1], target_len - cur), dtype=cat.dtype)
            cat = torch.cat([cat, pad], dim=-1)
    return {"waveform": cat, "sample_rate": sr}


class TelaTimelineBridge:
    """Execute a MiniMax H3 Material Planner timeline on a local tela-serve instance."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plan": ("*", {"tooltip": "Connect Material Plan (or Segment Plan) from MiniMax H3 Material Planner (H3 工作台)"}),
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
                "seed": ("INT", {"default": 1757682616, "min": 0, "max": 0xFFFFFFFF}),
                "steps": ("INT", {"default": 6, "min": 1, "max": 50}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "shift": ("STRING", {"default": "12/3"}),
                "continuity_mode": (["extend_mp4", "independent_trim"], {"default": "extend_mp4"}),
            },
            "optional": {
                "max_segments": ("INT", {"default": 0, "min": 0, "max": 64, "tooltip": "0 = render all workbench segments; N>0 = render only first N segments (debug)"}),
                "latent_upscaler": ("STRING", {"default": "", "tooltip": "Optional tela --latent-upscaler spec (bare model name, no path), e.g. <upscaler-model>:size=x2:denoise=0.4:steps=1 (leave empty to disable)"}),
                "use_workbench_second_pass": ("BOOLEAN", {"default": False, "tooltip": "If True and workbench secondPass=true, append workbench secondPassModel to latent_upscaler automatically"}),
                "extra_options": ("STRING", {"multiline": True, "default": "", "tooltip": "Extra tela options, one key=value per line (e.g. step-cache=off or spark=on). Passed via HTTP 'options'"}),
                "output_dir": ("STRING", {"default": "./output/tela_workbench"}),
                "poll_interval_s": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 10.0, "step": 0.2}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("merged_images", "merged_audio", "merged_mp4_path", "report")
    FUNCTION = "render"
    CATEGORY = "MiniMax-H3/tela"

    def _submit_and_wait(self, base, payload, poll_interval_s):
        job = _http_json(base + "/v1/videos", method="POST", payload=payload, timeout=120)
        job_id = job.get("id")
        if not job_id:
            raise RuntimeError(f"tela /v1/videos returned no job id: {str(job)[:300]}")
        try:
            while job.get("status") in ("queued", "in_progress"):
                try:
                    import comfy.model_management as mm
                    mm.throw_exception_if_processing_interrupted()
                except ImportError:
                    pass
                time.sleep(float(poll_interval_s))
                job = _http_json(f"{base}/v1/videos/{job_id}", timeout=60)
            if job.get("status") != "completed":
                raise RuntimeError(f"tela job {job_id} {job.get('status')}: {job.get('error')}")
            return _http_bytes(f"{base}/v1/videos/{job_id}/content", timeout=600)
        except BaseException as exc:
            try:
                req = urllib.request.Request(f"{base}/v1/videos/{job_id}", method="DELETE")
                urllib.request.urlopen(req, timeout=10).read()
            except Exception:
                pass
            raise exc

    def render(
        self,
        plan,
        server_url,
        seed,
        steps,
        cfg,
        shift,
        continuity_mode="extend_mp4",
        max_segments=0,
        latent_upscaler="",
        use_workbench_second_pass=False,
        extra_options="",
        output_dir="./output/tela_workbench",
        poll_interval_s=1.0,
    ):
        base = (server_url or DEFAULT_SERVER_URL).strip().rstrip("/")
        segments, wb_sp, wb_model, wb_steps = _extract_segments(plan)
        if max_segments and int(max_segments) > 0:
            segments = segments[: int(max_segments)]
        if not segments:
            raise ValueError("Workbench plan produced 0 segments")

        out_dir = output_dir.strip() or os.path.join(tempfile.gettempdir(), "tela_workbench")
        os.makedirs(out_dir, exist_ok=True)
        run_tag = time.strftime("%Y%m%d_%H%M%S")
        batch_dir = tempfile.mkdtemp(prefix=f"run_{run_tag}_", dir=out_dir)

        opts = []
        if shift.strip():
            opts.append(f"shift={shift.strip()}")
        for line in (extra_options or "").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                opts.append(line if "=" in line else f"{line}=on")

        lu_spec = (latent_upscaler or "").strip()
        if use_workbench_second_pass and wb_sp and not lu_spec and wb_model:
            wb_model_base = os.path.basename(wb_model)
            lu_spec = f"{wb_model_base}:size=x2"
            if wb_steps:
                lu_spec += f":steps={int(wb_steps)}"

        try:
            from comfy.utils import ProgressBar
            pbar = ProgressBar(len(segments))
        except Exception:
            pbar = None

        kept_images = []
        audio_parts = []
        log_lines = []
        prev_mp4_for_extend = None

        for idx, seg in enumerate(segments):
            t0 = time.time()
            length = int(seg["length"])
            eff_overlap = int(seg["overlap"])
            payload = {
                "prompt": seg["prompt"],
                "size": f"{int(seg['width'])}x{int(seg['height'])}",
                "frames": length,
                "seed": int((int(seed) + idx) % (2 ** 32)),
                "steps": int(steps),
                "cfg": float(cfg),
                "audio": "generate",
            }
            seg_opts = list(opts)
            if lu_spec:
                seg_opts.append(f"latent-upscaler={lu_spec}")
            if eff_overlap > 0 and idx > 0 and continuity_mode == "extend_mp4" and prev_mp4_for_extend:
                # extend is a tela option (not a top-level JSON field).
                # :tail = take the last <overlap> frames of previous clip; anchor at target frame 0.
                # Mask-bridge mode conflicts with latent-upscaler -> use :soft when upscaling.
                soft = ":soft" if lu_spec else ""
                seg_opts.append(f"extend={prev_mp4_for_extend}:{eff_overlap}:tail{soft}")
            if seg_opts:
                payload["options"] = seg_opts

            # Reference images and reference audios (as local file URIs or paths).
            # Pass data URIs so tela-serve never depends on path-root resolution.
            refs = []
            for im in seg["images"]:
                p = _resolve_input_path(im["file"])
                refs.append(_file_to_data_uri(p, "image/jpeg"))
            if refs:
                payload["refs"] = refs
            audios = []
            for au in seg["audios"]:
                p = _resolve_input_path(au["file"])
                audios.append(_file_to_data_uri(p, "audio/mpeg"))
            if audios:
                payload["audios"] = audios

            mp4_bytes = self._submit_and_wait(base, payload, poll_interval_s)
            seg_mp4 = os.path.join(batch_dir, f"seg{idx + 1:02d}.mp4")
            with open(seg_mp4, "wb") as f:
                f.write(mp4_bytes)

            images, audio_out = _decode_mp4_to_tensors(seg_mp4)
            sr = int(audio_out["sample_rate"])
            raw_frames = int(images.shape[0])
            # Trim leading overlap when extending from previous clip (tela --extend
            # output includes the anchor prefix frames). For independent_trim we
            # also drop `eff_overlap` leading frames to align workbench windows.
            trim_frames = eff_overlap if (idx > 0 and eff_overlap > 0) else 0
            if idx > 0 and trim_frames >= raw_frames:
                trim_frames = 0
            kept = images[trim_frames:] if trim_frames else images
            dt = time.time() - t0

            # Audio alignment: slice by exact trim duration, then fit to kept frame duration
            trim_samples = int(round(trim_frames / float(FPS) * sr))
            a_slice = _trim_audio_dict(audio_out, trim_samples)
            target_samples = int(round(kept.shape[0] / float(FPS) * sr))
            import torch
            if a_slice["waveform"].shape[-1] > target_samples:
                a_slice = _trim_audio_dict(a_slice, 0, target_samples)
            elif a_slice["waveform"].shape[-1] < target_samples:
                w = a_slice["waveform"]
                pad = torch.zeros((1, w.shape[1], target_samples - w.shape[-1]), dtype=w.dtype)
                a_slice["waveform"] = torch.cat([w, pad], dim=-1)

            kept_images.append(kept)
            audio_parts.append(a_slice)
            log_lines.append(
                f"seg {idx + 1}/{len(segments)}: req_frames={length}, overlap={eff_overlap}, "
                f"decoded={raw_frames}, kept={kept.shape[0]}, trim={trim_frames}, {dt:.1f}s -> {seg_mp4}"
            )
            if pbar is not None:
                pbar.update(1)
            prev_mp4_for_extend = seg_mp4

        import torch
        merged_images = torch.cat(kept_images, dim=0).contiguous()
        expected_samples = int(round(merged_images.shape[0] / float(FPS) * audio_parts[0]["sample_rate"]))
        merged_audio = _concat_audio(audio_parts, target_len=expected_samples)

        # 2026-12-27 perf: skip the redundant temp-mux encode. It used to write
        # batch_dir/merged_audio.wav + encode all merged frames with ffmpeg libx264
        # into batch_dir/merged.mp4 only as an encapsulation check, then delete it;
        # the one real deliverable is encoded downstream by SaveVideo. Keeping the
        # merged tensors untouched (no uint8 round-trip) saves CPU time, ~1 GB RAM
        # peak and one full libx264 pass per job.
        log_lines.append(
            f"merged: frames={merged_images.shape[0]} ({merged_images.shape[0]/float(FPS):.2f}s), "
            f"size={int(merged_images.shape[2])}x{int(merged_images.shape[1])}, audio_sr={merged_audio['sample_rate']} "
            f"(temp mux skipped; final encode by SaveVideo)"
        )

        # All frames/audio are already decoded into in-memory tensors (no downstream
        # node reads files from batch_dir), so it is safe to remove THIS run's temp
        # dir. Only batch_dir created by this call is removed; if anything above
        # raised, batch_dir is kept on disk for diagnosis.
        try:
            shutil.rmtree(batch_dir)
        except OSError as exc:
            log_lines.append(f"WARNING: intermediate cleanup failed: {batch_dir}: {exc}")
            log_lines.append("intermediate_policy: cleanup_failed")
        else:
            log_lines.append("Intermediate files removed; final output is owned by SaveVideo.")
            log_lines.append("intermediate_policy: cleanup_on_success")
        log_lines.append('merged_mp4_path: ""')
        log_lines.append("final_output_owner: SaveVideo")
        log_lines.append("桥接处理完成，中间文件已清理；唯一正式成片由下游 SaveVideo 写出。")
        return (merged_images, merged_audio, "", "\n".join(log_lines))


NODE_CLASS_MAPPINGS = {"TelaTimelineBridge": TelaTimelineBridge}
NODE_DISPLAY_NAME_MAPPINGS = {"TelaTimelineBridge": "H3 工作台 → tela 多段渲染桥"}

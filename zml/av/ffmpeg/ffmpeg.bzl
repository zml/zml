"""FFmpeg from the Bazel Central Registry, restricted to the components zml/av uses."""

load("@rules_cc//cc:defs.bzl", "cc_library")
load("@with_cfg.bzl", "with_cfg")

# Every other component, protocols included, stays disabled: zml/av only reads
# and writes through custom IO, and each extra demuxer is attack surface.
FFMPEG_COMPONENTS = [
    "h264_decoder",
    "hevc_decoder",
    "vp9_decoder",
    "mjpeg_decoder",
    "png_decoder",
    "ppm_decoder",
    # Not mp3_decoder: the registry orders codec_list alphabetically, so the
    # fixed-point decoder would shadow the float one upstream ffmpeg picks.
    "mp3float_decoder",
    "vorbis_decoder",
    "opus_decoder",
    "pcm_s16le_decoder",
    "aac_decoder",
    "flac_decoder",
    "rawvideo_decoder",
    # What chat clients upload besides the above: WebP and GIF images, Apple Lossless,
    # WAV in float, 24-bit and G.711, AIFF, and older AVI video.
    "webp_decoder",
    "gif_decoder",
    "bmp_decoder",
    "tiff_decoder",
    "alac_decoder",
    "pcm_f32le_decoder",
    "pcm_s24le_decoder",
    "pcm_mulaw_decoder",
    "pcm_alaw_decoder",
    "pcm_s16be_decoder",
    "mpeg4_decoder",
    # AV1 on the CPU through dav1d, and on a device through av1_decoder, which only
    # decodes through a hwaccel; //:third_party/ffmpeg/av1-after-dav1d.patch keeps dav1d first.
    "libdav1d_decoder",
    "av1_decoder",
    "aac_encoder",
    "flac_encoder",
    "png_encoder",
    "mjpeg_encoder",
    "ppm_encoder",
    "rawvideo_encoder",
    # What speech APIs return: WAV or raw PCM, G.711 for telephony, Opus, MP3, AAC, FLAC.
    "pcm_s16le_encoder",
    "pcm_f32le_encoder",
    "pcm_mulaw_encoder",
    "pcm_alaw_encoder",
    "libopus_encoder",
    "libmp3lame_encoder",
    "mov_demuxer",
    "matroska_demuxer",
    "ogg_demuxer",
    "wav_demuxer",
    "mp3_demuxer",
    "ivf_demuxer",
    "hevc_demuxer",
    "h264_demuxer",
    "image_jpeg_pipe_demuxer",
    "image_png_pipe_demuxer",
    "image_ppm_pipe_demuxer",
    "rawvideo_demuxer",
    "mpegts_demuxer",
    "flac_demuxer",
    "aac_demuxer",
    "pcm_s16le_demuxer",
    "pcm_f32le_demuxer",
    "image_webp_pipe_demuxer",
    "gif_demuxer",
    "image_bmp_pipe_demuxer",
    "image_tiff_pipe_demuxer",
    "aiff_demuxer",
    "avi_demuxer",
    "matroska_muxer",
    "mp4_muxer",
    "mov_muxer",
    "mpegts_muxer",
    "h264_muxer",
    "rawvideo_muxer",
    "wav_muxer",
    "pcm_s16le_muxer",
    "pcm_f32le_muxer",
    "ogg_muxer",
    "webm_muxer",
    "mp3_muxer",
    "adts_muxer",
    "flac_muxer",
    "h264_parser",
    "hevc_parser",
    "aac_parser",
    "mpegaudio_parser",
    "vorbis_parser",
    "opus_parser",
    "vp9_parser",
    "mjpeg_parser",
    "png_parser",
    "pnm_parser",
    "flac_parser",
    "gif_parser",
    "mpeg4video_parser",
    "h264_mp4toannexb_bsf",
    "extract_extradata_bsf",
]

# H.264 encoding comes from the platform's hardware encoder, so neither x264 (GPL)
# nor openh264 (not in the registry) ships with zml. Decoding uses the same hardware
# when there is one and falls back to the CPU decoders above.
_CUDA = Label("//platforms:cuda.enabled")
_METAL = Label("//platforms:metal.enabled")
_INTEL_AMD = Label("//zml/av/ffmpeg:intel_amd.enabled")
_ONEAPI = Label("//platforms:oneapi.enabled")
_LINUX = Label("@platforms//os:linux")

_HARDWARE_COMPONENTS = {
    "av1_nvdec_hwaccel": _CUDA,
    "av1_videotoolbox_hwaccel": _METAL,
    "h264_nvdec_hwaccel": _CUDA,
    "h264_nvenc_encoder": _CUDA,
    "h264_videotoolbox_encoder": _METAL,
    "h264_videotoolbox_hwaccel": _METAL,
    "hevc_nvdec_hwaccel": _CUDA,
    "hevc_videotoolbox_hwaccel": _METAL,
    "vp9_nvdec_hwaccel": _CUDA,
    "vp9_videotoolbox_hwaccel": _METAL,
    "av1_vaapi_hwaccel": _INTEL_AMD,
    "h264_vaapi_hwaccel": _INTEL_AMD,
    "hevc_vaapi_hwaccel": _INTEL_AMD,
    "vp9_vaapi_hwaccel": _INTEL_AMD,
    "av1_qsv_decoder": _ONEAPI,
    "h264_qsv_decoder": _ONEAPI,
    "hevc_qsv_decoder": _ONEAPI,
    "vp9_qsv_decoder": _ONEAPI,
    "av1_vulkan_hwaccel": _LINUX,
    "h264_vulkan_hwaccel": _LINUX,
    "hevc_vulkan_hwaccel": _LINUX,
    "vp9_vulkan_hwaccel": _LINUX,
}

def _enable_components(builder):
    builder = builder.set(Label("@ffmpeg//:enable_openssl"), False)
    builder = builder.set(Label("@ffmpeg//:libva"), Label("//zml/av/ffmpeg:libva"))
    builder = builder.set(Label("@ffmpeg//:libvpl"), Label("//zml/av/ffmpeg:libvpl"))
    for component in FFMPEG_COMPONENTS:
        builder = builder.set(Label("@ffmpeg//:enable_" + component), True)
    for component, platform in _HARDWARE_COMPONENTS.items():
        builder = builder.set(Label("@ffmpeg//:enable_" + component), select({
            platform: True,
            "//conditions:default": False,
        }))
    return builder

ffmpeg_library, _ffmpeg_library_internal = _enable_components(with_cfg(cc_library)).build()

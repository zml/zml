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
    "libdav1d_decoder",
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

# Hardware decoding and encoding, each vendor only on the OS it builds for.
FFMPEG_VIDEOTOOLBOX_COMPONENTS = [
    "h264_videotoolbox_hwaccel",
    "hevc_videotoolbox_hwaccel",
    "vp9_videotoolbox_hwaccel",
    "mpeg4_videotoolbox_hwaccel",
    "h264_videotoolbox_encoder",
    "hevc_videotoolbox_encoder",
]

# NVDEC and NVENC load libcuda, libnvcuvid and libnvidia-encode at runtime, so this links on any Linux host.
FFMPEG_NVIDIA_COMPONENTS = [
    "h264_nvdec_hwaccel",
    "hevc_nvdec_hwaccel",
    "vp9_nvdec_hwaccel",
    "mjpeg_nvdec_hwaccel",
    "mpeg4_nvdec_hwaccel",
    "h264_nvenc_encoder",
    "hevc_nvenc_encoder",
]

# VA-API links libva, so it is only built for oneAPI and ROCm.
FFMPEG_VAAPI_COMPONENTS = [
    "h264_vaapi_hwaccel",
    "hevc_vaapi_hwaccel",
    "vp9_vaapi_hwaccel",
    "mjpeg_vaapi_hwaccel",
    "mpeg4_vaapi_hwaccel",
]

def _enable_components(builder):
    # FFmpeg and the codec libraries rely on exact IEEE floats: under -ffast-math (from -Ofast)
    # video decoding slows down a hundredfold and libopus refuses to build.
    builder = builder.extend("copt", ["-fno-fast-math"])
    builder = builder.set(Label("@ffmpeg//:enable_openssl"), False)
    for component in FFMPEG_COMPONENTS:
        builder = builder.set(Label("@ffmpeg//:enable_" + component), True)
    for component in FFMPEG_VIDEOTOOLBOX_COMPONENTS:
        builder = builder.set(Label("@ffmpeg//:enable_" + component), select({
            "@platforms//os:macos": True,
            "//conditions:default": False,
        }))
    for component in FFMPEG_NVIDIA_COMPONENTS:
        builder = builder.set(Label("@ffmpeg//:enable_" + component), select({
            "@platforms//os:linux": True,
            "//conditions:default": False,
        }))
    for component in FFMPEG_VAAPI_COMPONENTS:
        builder = builder.set(Label("@ffmpeg//:enable_" + component), select({
            Label("//zml/av/ffmpeg:vaapi_enabled"): True,
            "//conditions:default": False,
        }))
    return builder

ffmpeg_library, _ffmpeg_library_internal = _enable_components(with_cfg(cc_library)).build()

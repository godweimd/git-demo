"""
cinekit — Pure-Python cinematic visualization, math typesetting, acoustic soundtrack,
and zero-IPC multi-process video rendering engine.

Provides high-aesthetic building blocks (lighting, bloom, math typesetting, sound design,
sharded H.264 rendering) without imposing rigid slide templates.
"""
from . import audio, canvas, chrome, easing, fonts, mascot, math_typeset, media, palette, plot, qa, renderer, shots, voice
from .audio import generate_bgm, mix_soundtrack
from .canvas import (
    DEFAULT_H,
    DEFAULT_W,
    composite_glow,
    draw_ambient_particles,
    draw_badge,
    draw_glass_card,
    draw_text_shadow,
    make_cinematic_bg,
)
from .chrome import active_subtitle, apply_dip_veil, draw_cinema_chrome
from .easing import (
    clamp,
    ease_in_out_cubic,
    ease_out_back,
    ease_out_cubic,
    ease_out_quint,
    lerp,
    lerp_color,
    smoothstep,
)
from .fonts import TextCapture, capture_drawn_text, get_font, resolve_font_path, verify_glyphs
from .mascot import (
    MOODS as MASCOT_MOODS,
    SIGMA_BLUE,
    SIGMA_CORAL,
    SIGMA_GOLD,
    SIGMA_MINT,
    SIGMA_VIOLET,
    draw_sigma_creature,
    draw_speech_bubble,
    speech_level_at,
)
from .math_typeset import (
    draw_badge_rich,
    draw_chi2_symbol,
    draw_fraction,
    draw_math_expr,
    draw_overbar_symbol,
    draw_radical_sign,
    draw_rich_text,
    measure_math_expr,
    measure_rich_text,
)
from .media import (
    apply_film_grade,
    draw_cinematic_backdrop,
    draw_feathered_portrait_half,
    draw_portrait_card,
    ken_burns_crop,
    load_image_cached,
)
from .plot import PlotArea, draw_axes, draw_bezier_beam, draw_glow_curve, fill_curve_gradient
from .qa import (
    DEFAULT_RUBRIC,
    AuditIssue,
    HardAuditReport,
    ReviewDecision,
    RubricDimension,
    audit_audio_track,
    audit_preview_dir,
    audit_video_file,
    build_review_packet,
    check_drawn_glyphs,
    check_frame_quality,
    check_motion_liveness,
    check_subtitle_readability,
    check_text_glyphs,
    parse_and_evaluate_review,
    run_hard_audit,
)
from .renderer import compute_render_fingerprint, render_previews, render_video
from .shots import (
    SAFE_STAGE,
    SHOT_REGISTRY,
    CameraRig,
    ShotSpec,
    Shotbook,
    apply_camera_rig,
    beat_active,
    beat_progress,
    current_beat_index,
    draw_figure_plate,
    draw_focus_box,
    draw_wireframe_cube_3d,
    draw_wrapped_text,
    get_safe_stage,
    list_shots,
    make_pitch_black_bg,
    register_shot,
    render_shot,
    shot_figure_spotlight,
    shot_formula_explainer,
    shot_hero_title,
    shot_kpi_metrics,
    shot_minimal_thesis,
    shot_portrait_math_split,
    shot_quote_takeaway,
    shot_split_compare,
    shot_step_pipeline,
    wrap_text,
    wrap_text_balanced,
)
from .voice import generate_voiceover, master_voice_file, probe_duration

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "audio", "canvas", "chrome", "easing", "fonts", "mascot", "math_typeset", "media", "palette", "plot", "qa", "renderer", "shots", "voice",
    "DEFAULT_W", "DEFAULT_H",
    "make_cinematic_bg", "draw_ambient_particles", "composite_glow", "draw_glass_card", "draw_text_shadow", "draw_badge",
    "active_subtitle", "draw_cinema_chrome", "apply_dip_veil",
    "clamp", "lerp", "lerp_color", "smoothstep", "ease_out_cubic", "ease_in_out_cubic", "ease_out_quint", "ease_out_back",
    "get_font", "resolve_font_path", "verify_glyphs", "TextCapture", "capture_drawn_text",
    "MASCOT_MOODS", "SIGMA_BLUE", "SIGMA_GOLD", "SIGMA_CORAL", "SIGMA_MINT", "SIGMA_VIOLET",
    "draw_sigma_creature", "draw_speech_bubble", "speech_level_at",
    "draw_fraction", "draw_radical_sign", "draw_overbar_symbol", "draw_chi2_symbol", "draw_rich_text", "measure_rich_text", "draw_badge_rich",
    "draw_math_expr", "measure_math_expr",
    "load_image_cached", "apply_film_grade", "ken_burns_crop", "draw_cinematic_backdrop", "draw_portrait_card", "draw_feathered_portrait_half",
    "PlotArea", "draw_axes", "fill_curve_gradient", "draw_glow_curve", "draw_bezier_beam",
    "SAFE_STAGE", "SHOT_REGISTRY", "CameraRig", "ShotSpec", "Shotbook",
    "get_safe_stage", "wrap_text", "wrap_text_balanced", "draw_wrapped_text", "beat_progress", "beat_active", "current_beat_index",
    "apply_camera_rig", "draw_figure_plate", "draw_focus_box", "make_pitch_black_bg", "draw_wireframe_cube_3d",
    "register_shot", "list_shots", "render_shot",
    "shot_hero_title", "shot_kpi_metrics", "shot_split_compare", "shot_figure_spotlight",
    "shot_step_pipeline", "shot_formula_explainer", "shot_quote_takeaway", "shot_portrait_math_split", "shot_minimal_thesis",
    "DEFAULT_RUBRIC", "AuditIssue", "HardAuditReport", "RubricDimension", "ReviewDecision",
    "check_text_glyphs", "check_drawn_glyphs", "check_subtitle_readability", "check_frame_quality", "audit_preview_dir",
    "check_motion_liveness", "audit_audio_track", "audit_video_file", "run_hard_audit",
    "build_review_packet", "parse_and_evaluate_review",
    "generate_voiceover", "master_voice_file", "probe_duration",
    "generate_bgm", "mix_soundtrack",
    "render_previews", "render_video", "compute_render_fingerprint",
]

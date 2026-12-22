# Seestar MCP v2 — AI Agent Quick Reference

Auto-generated from live server registration: **29 consolidated tools** (zero drift).

| Tool | Parameters | Description |
|---|---|---|
| `aurora_watch` | `action`, `kp_threshold`, `confirm` | Aurora watch: action='check' (live NOAA Kp) \| 'start' (wide-angle cancellable watch loop with auto-capture). |
| `capture` | `mode`, `count`, `interval_s`, `confirm` | Unified capture tool: mode='burst' \| 'hdr_moon' (bracketed) \| 'timelapse' \| 'panorama' (slewed) \| 'context_box'. |
| `comets` | `action`, `name`, `confirm` | Comet tracking: action='list' (cached MPC feed) \| 'track' (solar-safe goto when coords known + stack). |
| `device_ops` | `action`, `value`, `dx`, `dy`, `rotation_deg`, `confirm` | Hardware ops: action='filter_wheel' \| 'polar_align' \| 'plate_solve' \| 'reboot' \| 'shutdown' \| 'play_sound' \| 'calibrate_dual' \| 'rtsp_zoom'. |
| `dji_activetrack` | `action`, `subject_type`, `detected`, `meas_cx`, `meas_cy`, `dt`, `zoom_level`, `image_path`, `label`, `mode`, `stationary`, `execute`, `confirm` | DJI-style Kalman ActiveTrack + optional AI/Re-ID: action='step' \| 'reset' \| 'status' \| 'ai_status' \| 'lock_target' \| 'detect_step'. |
| `events` | `limit` | Return recent internal EventBus events (auto-park, captures, camera switches). |
| `focus` | `action`, `steps`, `preset_name` | Unified focus control: action='get' \| 'adjust' \| 'save_preset' \| 'load_preset' \| 'list_presets'. |
| `goto` | `target_name`, `ra`, `dec`, `confirm`, `solar_filter_confirmed` | Slew to target RA/Dec with confirm gate and 15° solar keep-out safety check. |
| `heater` | `enabled` | Toggle the built-in anti-dew heater (locked OFF automatically when indoors). |
| `horizon` | `action`, `images_dir`, `confirm` | 360° horizon mask: action='get' \| 'map' (supports offline images_dir, parallel Canny edges). |
| `imaging` | `action`, `gain`, `stack_ms`, `continuous_ms`, `restart`, `confirm` | Unified imaging control: action='stack' \| 'set_gain' \| 'set_exposure' \| 'snapshot'. |
| `jobs` | `action`, `job_id` | Inspect or cancel background jobs: action='list' \| 'get' \| 'cancel'. |
| `library` | `action`, `before_path`, `after_path`, `output_path`, `dry_run` | Library suite: action='review' \| 'sort' \| 'gallery_html' \| 'before_after' \| 'daily_showcase'. |
| `mega_photo` | `action`, `variant`, `ground_panels`, `sky_panels`, `lens`, `sky_stack_frames`, `ground_stack_frames`, `ground_rtsp_zoom`, `use_drizzle`, `apply_bortle_buster`, `input_dir`, `output_path`, `confirm` | Mega Photo suite: variant='hyper_360' \| 'sky_mega' \| 'hybrid_crisp' \| 'custom'; action='plan' \| 'run' \| 'stitch'. |
| `mosaic` | `kind`, `action`, `target_name`, `panels_x`, `panels_y`, `input_dir`, `output_path`, `target_width`, `confirm` | Mosaic planner/runner/8K stitcher: kind='milky_way' \| 'milky_way_arch' \| 'dso', action='plan' \| 'run' \| 'stitch'. |
| `move` | `angle_deg`, `speed`, `duration_s`, `confirm` | Slew continuously in angle_deg (0..359) at speed (1..1440) for duration_s (0.05..10.0 s). |
| `park` | `reason`, `confirm` | Stop all motion and return the telescope safely to its closed home/park position. |
| `plan_night` | `force_refresh` | Run parallel weather/dew + NOAA aurora check and return safety-aware night summary. |
| `plane_intercept` | `mode`, `radius_km`, `max_frames`, `confirm` | Aircraft intercept: mode='scan' (ADS-B CPA) \| 'acquire' (wide) \| 'closeup' (tele lead-flip) \| 'watch'. |
| `post_process` | `action`, `input_path`, `output_path`, `title`, `subtitle`, `blur_strength`, `dry_run` | Post-processing: action='reject_bad' (moves bad frames to rejected/) \| 'annotate'. |
| `preflight` | *(none)* | Run a green/yellow/red go/no-go preflight check before starting a session. |
| `process_astro` | `action`, `input_path`, `output_path`, `keep_fraction` | Astro processing: action='lucky_stack' \| 'pro_deep_sky' \| 'star_trails' \| 'star_trails_video' \| 'nightscape_dual' \| 'bortle_buster' \| 'drizzle_2x'. |
| `satellites` | `action`, `norad_id`, `confirm` | Satellites: action='passes' (SGP4 + CelesTrak TLE cache) \| 'track' (solar-safe SGP4 loop; default ISS 25544). |
| `scheduler` | `action`, `target_name`, `ra`, `dec`, `duration_s`, `index`, `file_path`, `confirm` | Unified persisted scheduler (full seestar_alp schema): action='get' \| 'create' \| 'add' \| 'remove' \| 'start' \| 'pause' \| 'export' \| 'import' \| 'dawn_guard'. |
| `scope_status` | *(none)* | Get live telescope state (battery, focus, lens, coordinates, park, heater, RTT). |
| `set_environment` | `is_indoors`, `location_label`, `lat`, `lon`, `elevation_m`, `timezone_name` | Update indoor/outdoor flag, location label, and observer coordinates atomically (validated). |
| `stop` | *(none)* | Immediately stop active slewing, live view, or stacking. |
| `view_mode` | `mode` | Switch telescope camera mode ('wide' for 43.5° or 'scenery'/'star'/'sun'/'moon' for 3.0° tele). |
| `wildlife_spot` | `mode`, `pet_name`, `max_frames`, `apply_bokeh`, `confirm` | Wildlife & pet spotter: mode='bird' \| 'dog' (anti-empty gate, ActiveTrack, isolated AI/Re-ID, tele closeup, bokeh). |
